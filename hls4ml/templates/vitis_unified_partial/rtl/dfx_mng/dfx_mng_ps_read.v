// SPDX-License-Identifier: Apache-2.0
// Based on the DFX4ML project by Tanawin, relicensed under Apache-2.0 for hls4ml.



// Answers register reads from the processor (PS). The register map is in dfx_mng.v.
module DFX_Mng_Ps_Read #(
    parameter NUM_REGION          = 2,
    parameter [8*32-1:0] RM_COUNT = {8'd2, 8'd2},

// ADDRESS & DATA
    parameter GLOB_ADDR_WIDTH     = 32, // Address width for AXI interface
    parameter GLOB_DATA_WIDTH     = 32, // Data width for AXI interface
    // REGISTER ADDRESS FIELDS: offset = bank | row | column | 2'b00
    parameter ADDR_BANK_LSB       = 14, parameter ADDR_BANK_WIDTH = 2, // bank 0 run state, bank 1 slot table
    parameter ADDR_ROW_LSB        =  6, parameter ADDR_ROW_WIDTH  = 8, // bank 0 register, bank 1 slot
    parameter ADDR_COL_LSB        =  2, parameter ADDR_COL_WIDTH  = 4, // bank 1 field
    // BANK 0
    parameter BANK0_CONTROL_WIDTH = 4,
    parameter BANK0_STATE_BIT_LEN = 4,
    parameter BANK0_QUERY_BIT_LEN = 32,
    // BANK 1
    parameter BANK1_INDEX_WIDTH          =  3, // 2 ^ 2 = 4 slots
    parameter BANK1_DATA_ADDR_WIDTH      = 32, // <---- DATA FROM DMA START ADDR
    parameter BANK1_DATA_SIZE_WIDTH      = 26,
    parameter BANK1_RM_SELECT_WIDTH      = 4, // total RMs of all regions, the sum of RM_COUNT
    parameter BANK1_PROFILE_RECON_WIDTH  = 32, // <---- PROFILER RECON
    parameter BANK1_PROFILE_EXEC_WIDTH   = 32, // <---- PROFILER EXEC
    parameter BANK1_DATA_POOL_MASK_WIDTH =  8  // <---- MASK OF MGS and DMA
) (

    input  wire clk,
    input  wire nreset,

    // Read Address Channel
    input  wire [GLOB_ADDR_WIDTH-1:0]  S_AXI_ARADDR,
    input  wire                        S_AXI_ARVALID,
    output wire                        S_AXI_ARREADY,

    // Read Data Channel
    output reg  [GLOB_DATA_WIDTH-1:0]  S_AXI_RDATA, ////// read data output acctually it is a wire
    output wire [1:0]                  S_AXI_RRESP,
    output wire                        S_AXI_RVALID,
    input  wire                        S_AXI_RREADY,

    output  reg[GLOB_ADDR_WIDTH-1:0]   b1_read_address_val,   //// the core takes the slot from bits ADDR_ROW_LSB and up
    output  reg                        b1_read_indexer_req,           // actually it is a wire
    ////// bank1 interconnect

    input wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_src_addr_send_val,
    input wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_src_size_send_val,
    input wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_des_addr_send_val,
    input wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_des_size_send_val,
    input wire [BANK1_PROFILE_RECON_WIDTH   -1: 0] b1_prof_recon_send_val,
    input wire [BANK1_PROFILE_EXEC_WIDTH    -1: 0] b1_prof_exec_send_val,
    input wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_recon_select_send_val,
    input wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_exec_select_send_val,
    input wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_load_mask_send_val,
    input wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_store_mask_send_val,
    input wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_complete_mask_send_val,
    input wire [BANK1_INDEX_WIDTH           -1: 0] b1_next_session_send_val,

    ////// bank0 interconnect
    // 0x00 CTRL: write only, no port
    input wire [BANK0_STATE_BIT_LEN -1: 0] b0_main_state_send_val,
    input wire [BANK0_STATE_BIT_LEN -1: 0] b0_recon_state_send_val,
    input wire [BANK0_STATE_BIT_LEN -1: 0] b0_exec_state_send_val,
    input wire [BANK1_INDEX_WIDTH   -1: 0] b0_last_session_send_val,
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_cur_query_send_val,
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_send_val,
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter_send_val,
    input wire [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr_send_val,
    input wire [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr_send_val,
    input wire                             b0_intr_ena_send_val,
    input wire                             b0_intr_status_send_val,
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf_send_val
    // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no port



);

// address fields of the read, see the register map in dfx_mng.v
wire [ADDR_BANK_WIDTH-1: 0] read_bank = b1_read_address_val[ADDR_BANK_LSB +: ADDR_BANK_WIDTH];
wire [ADDR_ROW_WIDTH -1: 0] read_row  = b1_read_address_val[ADDR_ROW_LSB  +: ADDR_ROW_WIDTH ];
wire [ADDR_COL_WIDTH -1: 0] read_col  = b1_read_address_val[ADDR_COL_LSB  +: ADDR_COL_WIDTH ];

localparam ST_IDLE      = 3'b000;
localparam ST_READFETCH = 3'b001;
localparam ST_READWAIT  = 3'b011;  // extra cycle: let b1_*_read_val latch the updated indexer
localparam ST_READDATA  = 3'b010;


reg[2:0]            state; // State variable for FSM


///////// main control state machine
always @(posedge clk or negedge nreset ) begin
    if (~nreset) begin
        state <= ST_IDLE;
        b1_read_indexer_req <= 0;
    end else begin
        case (state)
            ST_IDLE: begin
                if (S_AXI_ARVALID) begin
                    state <= ST_READFETCH;
                    b1_read_address_val <= S_AXI_ARADDR;
                    b1_read_indexer_req  <= 1;
                end
            end
            ST_READFETCH: begin // cycle 1: b1_read_indexer latches the new slot index
                b1_read_indexer_req <= 0;
                if (read_bank == 2'b01)
                    state <= ST_READWAIT;  // Bank 1: need one more cycle for _read_val to settle
                else
                    state <= ST_READDATA;
            end
            ST_READWAIT: begin // cycle 2: b1_*_read_val latches data from the updated indexer
                state <= ST_READDATA;
            end
            ST_READDATA: begin
                if (S_AXI_RREADY) begin ///// send data response immediately
                    state <= ST_IDLE;
                end
            end
            default: begin
                state <= ST_IDLE; // Default case to handle unexpected states
            end

        endcase
    end
end

////////// main control output wires

/////////////// read address channel
assign S_AXI_ARREADY = (state == ST_IDLE) && S_AXI_ARVALID; // Ready to accept read address when
/////////////// read data channel
assign S_AXI_RRESP   = 2'b00;
assign S_AXI_RVALID  = (state == ST_READDATA);

// ext_bank1_out_index removed — was undeclared and unused

always @(*) begin

    S_AXI_RDATA       = 0; // Default case for unsupported addresses

    if (state == ST_READDATA)begin
        if (read_bank == 2'b00) begin

            case (read_row)
                8'h00:   begin S_AXI_RDATA = 0                                                                           ; end
                8'h01:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK0_STATE_BIT_LEN){1'b0}}, b0_main_state_send_val        }; end
                8'h02:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK0_STATE_BIT_LEN){1'b0}}, b0_recon_state_send_val       }; end
                8'h03:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK0_STATE_BIT_LEN){1'b0}}, b0_exec_state_send_val        }; end
                8'h04:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_INDEX_WIDTH  ){1'b0}}, b0_last_session_send_val      }; end
                8'h05:   begin S_AXI_RDATA =                                                 b0_cur_query_send_val          ; end
                8'h06:   begin S_AXI_RDATA =                                                 b0_amt_query_send_val          ; end
                8'h07:   begin S_AXI_RDATA =                                                 b0_amt_query_per_iter_send_val ; end
                8'h08:   begin S_AXI_RDATA =                                                 b0_dma_ip_addr_send_val        ; end
                8'h09:   begin S_AXI_RDATA =                                                 b0_pr_ip_addr_send_val         ; end
                8'h0A:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-1){1'b0}}                  , b0_intr_ena_send_val          }; end
                8'h0B:   begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-1){1'b0}}                  , b0_intr_status_send_val       }; end
                8'h0C:   begin S_AXI_RDATA =                                                 b0_mperf_send_val              ; end
                8'h0D:   begin S_AXI_RDATA = NUM_REGION                                                                     ; end
                default: begin
                    // rows 0x10 + r: RM count of region r
                    if (read_row >= 8'h10 && read_row < 8'h10 + NUM_REGION)
                        S_AXI_RDATA = RM_COUNT[8*(read_row - 8'h10) +: 8];
                    else
                        S_AXI_RDATA = 0;
                end
            endcase

        end else if (read_bank == 2'b01) begin

            case (read_col)
                4'b0000:  begin S_AXI_RDATA = b1_dma_src_addr_send_val                                                               ; end
                4'b0001:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_DATA_SIZE_WIDTH    ){1'b0}},  b1_dma_src_size_send_val       }; end
                4'b0010:  begin S_AXI_RDATA =                                                        b1_dma_des_addr_send_val        ; end
                4'b0011:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_DATA_SIZE_WIDTH    ){1'b0}},  b1_dma_des_size_send_val       }; end
                4'b0100:  begin S_AXI_RDATA =                                                        b1_prof_recon_send_val          ; end
                4'b0101:  begin S_AXI_RDATA =                                                        b1_prof_exec_send_val           ; end
                4'b0110:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_RM_SELECT_WIDTH    ){1'b0}},  b1_vs_rm_recon_select_send_val }; end
                4'b0111:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_RM_SELECT_WIDTH    ){1'b0}},  b1_vs_rm_exec_select_send_val  }; end
                4'b1000:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_DATA_POOL_MASK_WIDTH){1'b0}}, b1_load_mask_send_val          }; end
                4'b1001:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_DATA_POOL_MASK_WIDTH){1'b0}}, b1_store_mask_send_val         }; end
                4'b1010:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_DATA_POOL_MASK_WIDTH){1'b0}}, b1_complete_mask_send_val      }; end
                4'b1011:  begin S_AXI_RDATA = {{(GLOB_DATA_WIDTH-BANK1_INDEX_WIDTH         ){1'b0}}, b1_next_session_send_val       }; end

            endcase

        end
    end
end

endmodule
