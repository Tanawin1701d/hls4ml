// SPDX-License-Identifier: Apache-2.0
// Based on the DFX4ML project by Tanawin, relicensed under Apache-2.0 for hls4ml.
// Writes the AXI DMA registers and the kernel control (batch_size, ap_start) of the executing region.
module DFX_Mng_Dma_Kernel_Write #(
     // ADDRESS & DATA
    parameter GLOB_ADDR_WIDTH     = 32, // Address width for AXI interface
    parameter GLOB_DATA_WIDTH     = 32, // Data width for AXI interface
    // BANK 0
    parameter BANK0_QUERY_BIT_LEN = 32,
    // BANK 1
    parameter BANK1_INDEX_WIDTH          =  3, // 2 ^ 2 = 4 slots
    parameter BANK1_DATA_ADDR_WIDTH      = 32, // <---- DATA FROM DMA START ADDR
    parameter BANK1_DATA_SIZE_WIDTH      = 26,
    parameter BANK1_RM_SELECT_WIDTH      =  4, // total RMs of all regions, the sum of RM_COUNT
    parameter BANK1_PROFILE_RECON_WIDTH  = 32, // <---- PROFILER RECON
    parameter BANK1_PROFILE_EXEC_WIDTH   = 32, // <---- PROFILER EXEC
    parameter BANK1_DATA_POOL_MASK_WIDTH =  8, // <---- MASK OF MGS and DMA
    // REGION PARAMETER
    parameter NUM_REGION                 = 1, // number of reconfigurable regions
    parameter PR_CTRL_STRIDE             = 32'h0001_0000, // address step between the PR ctrl ports of two regions
    // DMA CONTROL PARAMETER
    parameter DMA_INIT_TASK_CNT          = 8, //// (reset interrupt + startReadChannel + baseAddr0 + size0) + (startWriteChannel + baseAddr1 + size1)
    parameter DMA_EXEC_TASK_CNT          = 1,
    // PR  CONTROL PARAMETER
    parameter PR_CTRL_TASK_CNT           = 2  //// (set batch_size + ap_start)
)(
    input  wire                        clk,
    input  wire                        nreset,

    // AXI Lite Write Address Channel
    output  reg [GLOB_ADDR_WIDTH-1:0]  M_AXI_AWADDR, ///// actually it is wire
    output  wire                       M_AXI_AWVALID,
    input   wire                       M_AXI_AWREADY,

    // AXI Lite Write Data Channel
    output  reg [GLOB_DATA_WIDTH-1:0]     M_AXI_WDATA, ///// actually it is wire
    output  wire[(GLOB_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output  wire                          M_AXI_WVALID,
    input   wire                          M_AXI_WREADY,

    // AXI Lite Write Response Channel
    input  wire [1:0]                     M_AXI_BRESP,
    input  wire                           M_AXI_BVALID,
    output wire                           M_AXI_BREADY,

    // bank 0 registers: batch size for the kernels, DMA and kernel control base addresses
    // 0x00 CTRL        : not used by this module, no port
    // 0x01 MAIN_STATE  : not used by this module, no port
    // 0x02 RECON_STATE : not used by this module, no port
    // 0x03 EXEC_STATE  : not used by this module, no port
    // 0x04 LAST_SESSION: not used by this module, no port
    // 0x05 CUR_QUERY   : not used by this module, no port
    // 0x06 AMT_QUERY   : not used by this module, no port
    input  wire [BANK0_QUERY_BIT_LEN-1: 0] b0_amt_query_per_iter_read_val,
    input  wire [GLOB_ADDR_WIDTH-1: 0]     b0_dma_ip_addr,
    input  wire [GLOB_ADDR_WIDTH -1: 0]    b0_pr_ip_addr,
    // 0x0A INTR_ENA    : not used by this module, no port
    // 0x0B INTR_STATUS : not used by this module, no port
    // 0x0C MPERF       : not used by this module, no port
    // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: not used by this module, no port

    // bank 1 fields of the current slot
    input wire [BANK1_DATA_ADDR_WIDTH -1:0] b1_dma_src_addr_send_val,      // actually it is a reg
    input wire [BANK1_DATA_SIZE_WIDTH -1:0] b1_dma_src_size_send_val,      // actually it is a reg
    input wire [BANK1_DATA_ADDR_WIDTH -1:0] b1_dma_des_addr_send_val,
    input wire [BANK1_DATA_SIZE_WIDTH -1:0] b1_dma_des_size_send_val,
    // 0x4 PROF_RECON   : not used by this module, no port
    // 0x5 PROF_EXEC    : not used by this module, no port
    // 0x6 RECON_SEL    : not used by this module, no port
    input wire [BANK1_RM_SELECT_WIDTH-1: 0] b1_vs_rm_exec_select_send_val,
    // 0x8 LOAD_MASK    : not used by this module, no port
    // 0x9 STORE_MASK   : not used by this module, no port
    // 0xA COMPLETE_MASK: not used by this module, no port
    // 0xB NEXT         : not used by this module, no port
    input wire [7:0]                        dfx_exec_region_idx,

    // slave input
    input   wire[DMA_INIT_TASK_CNT -1: 0] dma_init_task   , ///// trigger slave dma to do somthing
    output  reg [DMA_INIT_TASK_CNT -1: 0] dma_fin_task    , /// it is wire not reg
    input   wire[PR_CTRL_TASK_CNT  -1: 0] pr_ctrl_task    , /// it is wire not reg
    output  reg [PR_CTRL_TASK_CNT  -1: 0] pr_ctrl_fin_task  ///// trigger slave kernel in pr to do somthing

);


/**
* This module supposed to connet to dma
*
*
**/

//////// DMA, offsets from DMA_IP_ADDR
// read channel, MM2S
wire[GLOB_ADDR_WIDTH-1: 0] dmSrcStatusADDR     = b0_dma_ip_addr + 32'h04; // MM2S_DMASR, status
wire[GLOB_ADDR_WIDTH-1: 0] dmaSrcCtrlADDR      = b0_dma_ip_addr + 32'h00; // MM2S_DMACR, control
wire[GLOB_ADDR_WIDTH-1: 0] dmaSrcDataAddrADDR  = b0_dma_ip_addr + 32'h18; // MM2S_SA, source address
wire[GLOB_ADDR_WIDTH-1: 0] dmaSrcDataSizeADDR  = b0_dma_ip_addr + 32'h28; // MM2S_LENGTH, bytes; writing it starts the transfer
// write channel, S2MM
wire[GLOB_ADDR_WIDTH-1: 0] dmDesStatusADDR     = b0_dma_ip_addr + 32'h34; // S2MM_DMASR, status
wire[GLOB_ADDR_WIDTH-1: 0] dmaDesCtrlADDR      = b0_dma_ip_addr + 32'h30; // S2MM_DMACR, control
wire[GLOB_ADDR_WIDTH-1: 0] dmaDesDataAddrADDR  = b0_dma_ip_addr + 32'h48; // S2MM_DA, destination address
wire[GLOB_ADDR_WIDTH-1: 0] dmaDesDataSizeADDR  = b0_dma_ip_addr + 32'h58; // S2MM_LENGTH, bytes; writing it starts the transfer

//////// PR CTRL, the kernel of the executing region; each region has its own port, PR_CTRL_STRIDE apart
wire[GLOB_ADDR_WIDTH-1: 0] prCtrlApCtrlADDR    = b0_pr_ip_addr + 32'h00 + dfx_exec_region_idx * PR_CTRL_STRIDE;
wire[GLOB_ADDR_WIDTH-1: 0] prCtrlBatchSizeADDR = b0_pr_ip_addr + 32'h10 + dfx_exec_region_idx * PR_CTRL_STRIDE;


localparam STATUS_IDLE   = 4'b0000;
localparam STATUS_WADDR  = 4'b0001;
localparam STATUS_WDATA  = 4'b0010;
localparam STATUS_RESP   = 4'b0100;
localparam STATUS_UNLOCK = 4'b1000;

/**
control main state machine
*/

reg[3:0] state;

always @(posedge clk or negedge nreset) begin

    if (~nreset)begin
        state <= STATUS_IDLE;
    end else begin
        case(state)
            STATUS_IDLE: begin
                if ( (dma_init_task != 0) | (pr_ctrl_task != 0)) begin state <= STATUS_WADDR; end
            end
            STATUS_WADDR: begin
                if (M_AXI_AWREADY) begin state <= STATUS_WDATA; end
            end
            STATUS_WDATA: begin
                if (M_AXI_WREADY) begin state <= STATUS_RESP; end
            end
            STATUS_RESP: begin
                if (M_AXI_BVALID) begin state <= STATUS_UNLOCK; end
            end
            STATUS_UNLOCK: begin
                state <= STATUS_IDLE;
            end

            default: begin
                state <= STATUS_IDLE;
            end
        endcase
    end
end

//// address channel
assign M_AXI_AWVALID = (state == STATUS_WADDR);
//// data channel
assign M_AXI_WSTRB   = 4'b1111;
assign M_AXI_WVALID  = (state == STATUS_WDATA);
//// resChannel
assign M_AXI_BREADY  = (state == STATUS_RESP);

///// manage address

always @ (*) begin

    M_AXI_AWADDR = 0;
    M_AXI_WDATA  = 0;

    dma_fin_task     = 0;
    pr_ctrl_fin_task = 0;

    if (dma_init_task != 0)begin

        if (state == STATUS_UNLOCK)begin //// STATUS_UNLOCK is one cycle
            dma_fin_task = dma_init_task;
        end

        case(dma_init_task)

        //////////////////// set STATUS of SRC side

            8'b00000001: begin
                        M_AXI_AWADDR = dmSrcStatusADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - 13){1'b0}}, 13'b1_0000_0000_0000}; //// start command
            end
        //////////////////// set STATUS of DES side
            8'b00000010: begin
                        M_AXI_AWADDR = dmDesStatusADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - 13){1'b0}}, 13'b1_0000_0000_0000}; //// start command
            end
        //////////////////// set READ (RUN/SRCADDR/SRCSIZE)
            8'b00000100: begin
                        M_AXI_AWADDR = dmaSrcCtrlADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - 13){1'b0}}, 13'b1_0000_0000_0001}; //// start command
                    end
            8'b00001000: begin
                        M_AXI_AWADDR = dmaSrcDataAddrADDR;
                        M_AXI_WDATA  = b1_dma_src_addr_send_val;

                    end
            8'b00010000: begin
                        M_AXI_AWADDR = dmaSrcDataSizeADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - BANK1_DATA_SIZE_WIDTH){1'b0}}, b1_dma_src_size_send_val};
                    end
            //////////////////// set WRITE (RUN/DESADDR/DESSIZE)
            8'b00100000: begin
                        M_AXI_AWADDR = dmaDesCtrlADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - 13){1'b0}}, 13'b1_0000_0000_0001}; //// start command
                    end
            8'b01000000: begin
                        M_AXI_AWADDR = dmaDesDataAddrADDR;
                        M_AXI_WDATA  = b1_dma_des_addr_send_val;
                    end
            8'b10000000: begin
                        M_AXI_AWADDR = dmaDesDataSizeADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH - BANK1_DATA_SIZE_WIDTH){1'b0}}, b1_dma_des_size_send_val};
                    end
            default: begin
                        M_AXI_AWADDR          = 0;
                        M_AXI_WDATA           = 0;
                        dma_fin_task          = 0;
                    end
        endcase
    end else if (pr_ctrl_task != 0) begin

        if (state == STATUS_UNLOCK) begin
            pr_ctrl_fin_task = pr_ctrl_task;
        end

        case (pr_ctrl_task)
            2'b01: begin // PR_CTRL_TASK_BATCH_SIZE: write batchSize to offset 0x10
                        M_AXI_AWADDR = prCtrlBatchSizeADDR;
                        M_AXI_WDATA  = b0_amt_query_per_iter_read_val;
                   end
            2'b10: begin // PR_CTRL_TASK_AP_START: write ap_start (bit 0) to offset 0x00
                        M_AXI_AWADDR = prCtrlApCtrlADDR;
                        M_AXI_WDATA  = {{(GLOB_DATA_WIDTH-1){1'b0}}, 1'b1};
                   end
            default: begin
                        M_AXI_AWADDR     = 0;
                        M_AXI_WDATA      = 0;
                        pr_ctrl_fin_task = 0;
                    end
        endcase

    end

end

endmodule
