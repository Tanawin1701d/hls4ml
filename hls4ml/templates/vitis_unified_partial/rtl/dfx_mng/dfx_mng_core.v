// SPDX-License-Identifier: Apache-2.0
// Based on the DFX4ML project by Tanawin, relicensed under Apache-2.0 for hls4ml.
module DFX_Mng_Core #(
    // ADDRESS & DATA
    parameter GLOB_ADDR_WIDTH     = 32, // Address width for AXI interface
    parameter GLOB_DATA_WIDTH     = 32, // Data width for AXI interface
    // REGISTER ADDRESS FIELDS: offset = bank | row | column | 2'b00
    parameter ADDR_BANK_LSB       = 14, parameter ADDR_BANK_WIDTH = 2, // bank 0 run state, bank 1 slot table
    parameter ADDR_ROW_LSB        =  6, parameter ADDR_ROW_WIDTH  = 8, // bank 0 register, bank 1 slot
    parameter ADDR_COL_LSB        =  2, parameter ADDR_COL_WIDTH  = 4, // bank 1 field
    parameter NUM_REGION          = 2 ,
    // RM count of each region, 8 bits per region, region 0 in the low byte; see region_of_rm below
    parameter [8*32-1:0] RM_COUNT = {8'd2, 8'd2},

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
    parameter BANK1_DATA_POOL_MASK_WIDTH =  8, // <---- MASK OF MGS and DMA
    // DMA CONTROL PARAMETER
    parameter DMA_INIT_TASK_CNT   = 8, //// (reset interrupt + startReadChannel + baseAddr0 + size0) + (startWriteChannel + baseAddr1 + size1)
    parameter DMA_EXEC_TASK_CNT   = 1,
    // PR  CONTROL PARAMETER
    parameter PR_CTRL_TASK_CNT    = 2  //// (set batch_size + ap_start)
) (
    input wire clk,
    input wire nreset,
    //////////////////////////////////
    //////// BANK 0 READ /////////////
    //////////////////////////////////
    // 0x00 CTRL       : write only, no port
    output wire [BANK0_STATE_BIT_LEN -1: 0] b0_main_state_read_val,
    output wire [BANK0_STATE_BIT_LEN -1: 0] b0_recon_state_read_val,
    output wire [BANK0_STATE_BIT_LEN -1: 0] b0_exec_state_read_val,
    output wire [BANK1_INDEX_WIDTH   -1: 0] b0_last_session_read_val,
    output wire [BANK0_QUERY_BIT_LEN -1: 0] b0_cur_query_read_val,
    output wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_read_val,
    output wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter_read_val,
    output wire [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr_read_val,
    output wire [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr_read_val,
    output wire                             b0_intr_ena_read_val,
    output wire                             b0_intr_status_read_val,
    output wire [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf_read_val,
    // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no port
    //////////////////////////////////
    //////// BANK 0 WRITE ////////////
    //////////////////////////////////
    input wire [BANK0_CONTROL_WIDTH -1: 0] b0_control_cmd_write_val        , input wire b0_control_cmd_write_req,
    // 0x01 MAIN_STATE : read only, no port
    // 0x02 RECON_STATE: read only, no port
    // 0x03 EXEC_STATE : read only, no port
    input wire [BANK1_INDEX_WIDTH   -1: 0] b0_last_session_write_val       , input wire b0_last_session_write_req,
    // 0x05 CUR_QUERY  : read only, no port
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_write_val          , input wire b0_amt_query_write_req         ,
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter_write_val , input wire b0_amt_query_per_iter_write_req,
    input wire [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr_write_val        , input wire b0_dma_ip_addr_write_req       ,
    input wire [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr_write_val        , input wire b0_pr_ip_addr_write_req         ,
    input wire                             b0_intr_ena_write_val           , input wire b0_intr_ena_write_req          ,
    // 0x0B INTR_STATUS: read only, no port
    input wire [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf_write_val              , input wire b0_mperf_write_req,
    // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no port

    //////////////////////////////////
    //////// BANK 1 READ /////////////
    //////////////////////////////////
    input  wire                                    b1_read_indexer_req,
    input  wire [GLOB_ADDR_WIDTH            -1: 0] b1_read_address_val,

    output reg [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_src_addr_read_val      ,
    output reg [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_src_size_read_val      ,
    output reg [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_des_addr_read_val      ,
    output reg [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_des_size_read_val      ,
    output reg [BANK1_PROFILE_RECON_WIDTH   -1: 0] b1_prof_recon_read_val        ,
    output reg [BANK1_PROFILE_EXEC_WIDTH    -1: 0] b1_prof_exec_read_val         ,
    output reg [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_recon_select_read_val,
    output reg [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_exec_select_read_val ,
    output reg [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_load_mask_read_val         ,
    output reg [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_store_mask_read_val        ,
    output reg [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_complete_mask_read_val     ,
    output reg [BANK1_INDEX_WIDTH           -1: 0] b1_next_session_read_val      ,

    //////////////////////////////////
    //////////// BANK 1 WRITE ////////
    //////////////////////////////////
    input  wire [GLOB_ADDR_WIDTH-1         : 0] b1_write_address_val,

    input  wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_src_addr_write_val       , input  wire  b1_dma_src_addr_write_req      ,
    input  wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_src_size_write_val       , input  wire  b1_dma_src_size_write_req      ,
    input  wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_des_addr_write_val       , input  wire  b1_dma_des_addr_write_req      ,
    input  wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_des_size_write_val       , input  wire  b1_dma_des_size_write_req      ,
    input  wire [BANK1_PROFILE_RECON_WIDTH   -1: 0] b1_prof_recon_write_val         , input  wire  b1_prof_recon_write_req        ,
    input  wire [BANK1_PROFILE_EXEC_WIDTH    -1: 0] b1_prof_exec_write_val          , input  wire  b1_prof_exec_write_req         ,
    input  wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_recon_select_write_val , input  wire  b1_vs_rm_recon_select_write_req,
    input  wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_exec_select_write_val  , input  wire  b1_vs_rm_exec_select_write_req ,
    input  wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_load_mask_write_val          , input  wire  b1_load_mask_write_req         ,
    input  wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_store_mask_write_val         , input  wire  b1_store_mask_write_req        ,
    input  wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_complete_mask_write_val      , input  wire  b1_complete_mask_write_req     ,
    input  wire [BANK1_INDEX_WIDTH           -1: 0] b1_next_session_write_val       , input  wire  b1_next_session_write_req      ,

    //////////// DMA and PR ctrl
    output reg [DMA_INIT_TASK_CNT  -1:0]    dma_init_task,
    input  wire[DMA_INIT_TASK_CNT  -1:0]    dma_fin_task ,

    output reg [PR_CTRL_TASK_CNT   -1:0]    pr_ctrl_task    ,
    input  wire[PR_CTRL_TASK_CNT   -1:0]    pr_ctrl_fin_task,

    //////////// MGS Communication
    output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_store_reset,
    output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_load_reset ,
    output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_store_init ,
    output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_load_init  ,

    input  wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_fin,

    //////////// DFX Ctrl
    output wire[BANK1_RM_SELECT_WIDTH     -1: 0] dfx_recon_rm_program   ,
    input  wire[NUM_REGION                -1: 0] dfx_recon_region_nreset,

    //////////// region that executes in the current slot, held from the start of exec to the next slot
    output wire[NUM_REGION                -1: 0] dfx_exec_region_onehot,
    output reg [7:0]                             dfx_exec_region_idx

);

localparam BANK1_ROWS       = 1 << BANK1_INDEX_WIDTH;

// RM layout. The RMs of a region use consecutive RM select bits, region 0 first.
// rm_abs_idx: RM index over all regions, equal to its RM select bit.
// Example: NUM_REGION = 3, RM_COUNT = {8'd2, 8'd1, 8'd3} (3, 1 and 2 RMs), BANK1_RM_SELECT_WIDTH = 6:
//
//   rm_abs_idx (select bit)   5  4  3  2  1  0
//   region                    2  2  1  0  0  0
//   RM index in region        1  0  0  2  1  0
//
//   rm_offset(r) = first select bit of region r = 0, 3, 4
//   region_of_rm(rm_abs_idx) = r with rm_offset(r) <= rm_abs_idx < rm_offset(r) + rm_count(r)

// RM count of region r, byte r of RM_COUNT. Example {3,1,2}: rm_count(1) = 1
function integer rm_count;
    input integer region;
    begin
        rm_count = RM_COUNT[8*region +: 8];
    end
endfunction

// first select bit of region r, the sum of the counts before it. Example {3,1,2}: 0, 3, 4
function integer rm_offset;
    input integer region;
    integer r;
    begin
        rm_offset = 0;
        for (r = 0; r < region; r = r + 1)
            rm_offset = rm_offset + rm_count(r);
    end
endfunction

// region that holds the RM with absolute index rm_abs_idx. Example {3,1,2}: bits 0-2 -> 0, bit 3 -> 1, bits 4-5 -> 2
function integer region_of_rm;
    input integer rm_abs_idx;
    integer r;
    begin
        region_of_rm = 0;
        for (r = 0; r < NUM_REGION; r = r + 1)
            if (rm_abs_idx >= rm_offset(r) &&
                rm_abs_idx <  rm_offset(r) + rm_count(r))
                region_of_rm = r;
    end
endfunction

// smallest RM count of all regions, 0 means a region has no RM. dummy: Verilog-2001 needs one input
function integer smallest_rm_count;
    input integer dummy;
    integer r;
    begin
        smallest_rm_count = rm_count(0);
        for (r = 1; r < NUM_REGION; r = r + 1)
            if (rm_count(r) < smallest_rm_count) smallest_rm_count = rm_count(r);
    end
endfunction

localparam TOTAL_RM = rm_offset(NUM_REGION);

// a wrong layout stops elaboration: the missing module names the error
generate
    if (TOTAL_RM != BANK1_RM_SELECT_WIDTH) begin : check_rm_total
        ERROR_RM_COUNT_does_not_add_up_to_BANK1_RM_SELECT_WIDTH layout_error();
    end
    if (smallest_rm_count(0) == 0) begin : check_rm_empty
        ERROR_RM_COUNT_has_a_region_without_RM layout_error();
    end
endgenerate

// State machines. Main walks the slots. In each slot, recon and exec run side by side and meet in FIN_SYNC.
//
//   main    SHUTDOWN --start--> PROCESS --all_sync--> PRE_SHUTDOWN --next slot--> PROCESS
//              ^                                           |
//              +------------- last slot, run done ---------+
//
//   recon   SHUTDOWN -> REPROG -> W4SLAVERESET -> W4SLAVEOP -> FIN_SYNC --all_sync--> SHUTDOWN
//                         |       reset goes low   reset high    ^
//                         +-------------- RECON_SEL = 0 ---------+
//
//   exec    SHUTDOWN -> SKIP_CHECK -> INIT_PR_CTRL -> CLEAR_MGS -> INIT_MGS -> INIT_DMA
//                          |                                                     |
//                          |    +------------------------------------------------+
//                          |    v
//                          |    SET_DMA_LOAD -> SET_DMA_STORE -> TRIGGERING -> WAIT4FIN -> FIN_SYNC --all_sync--> SHUTDOWN
//                          |    (each SET_DMA step is skipped when its mask bit 0 is 0)    ^
//                          +---------------------------- EXEC_SEL = 0 ---------------------+
//
//   CTRL clear sends all three to SHUTDOWN. CTRL start sends main to PROCESS and the other two to SHUTDOWN.

localparam CTRL_CLEAR                        = 4'b0000;
localparam CTRL_SHUTDOWN                     = 4'b0001;
localparam CTRL_START                        = 4'b0010;

localparam STATE_MAIN_SHUTDOWN               = 4'b0000;
localparam STATE_MAIN_PROCESS                = 4'b0001;
localparam STATE_MAIN_PRE_SHUTDOWN           = 4'b0010;

localparam STATE_RECON_SHUTDOWN              = 4'b0000;
localparam STATE_RECON_REPROG                = 4'b0001;
localparam STATE_RECON_W4SLAVERESET          = 4'b0010;
localparam STATE_RECON_W4SLAVEOP             = 4'b0011;
localparam STATE_RECON_FIN_SYNC              = 4'b0100;

localparam STATE_EXEC_SHUTDOWN               = 4'b0000;
localparam STATE_EXEC_PR_CTRL_REQ_SKIP_CHECK = 4'b0001;
localparam STATE_EXEC_INITIALIZE_PR_CTRL     = 4'b0010; // initialize PR-controlled IP (set batch_size + ap_start)
localparam STATE_EXEC_CLEAR_MGS              = 4'b0011;
localparam STATE_EXEC_INITIALIZE_MGS         = 4'b0100; // initialize magic streamer, to reset magic streamer and start the streaming
localparam STATE_EXEC_INITIALIZE_DMA         = 4'b0101; // the state will reset the interrupt signal
localparam STATE_EXEC_SET_DMA_LOAD           = 4'b0110; // the system is setting the dma load, we can trigger the slave to do something
localparam STATE_EXEC_SET_DMA_STORE          = 4'b0111; // the system is setting the dma store, we can trigger the slave to do something
localparam STATE_EXEC_TRIGGERING             = 4'b1000;
localparam STATE_EXEC_WAIT4FIN               = 4'b1001;
localparam STATE_EXEC_FIN_SYNC               = 4'b1010;

///////////// task for dma
// dma_init_task is one-hot: one bit per AXI write to the DMA, shifted left after each write is done.
//
//   bit         7          6          5          4          3          2          1          0
//   step        |------- SET_DMA_STORE --------| |-------- SET_DMA_LOAD --------| |---- INIT_DMA -----|
//   register    S2MM_LEN   S2MM_DA    S2MM_CR    MM2S_LEN   MM2S_SA    MM2S_CR    S2MM_SR    MM2S_SR
//   offset      0x58       0x48       0x30       0x28       0x18       0x00       0x34       0x04
//   data        DES_SIZE   DES_ADDR   1 (run)    SRC_SIZE   SRC_ADDR   1 (run)    0x1000     0x1000
//
//   offset is from DMA_IP_ADDR. MM2S reads memory into the stream (load), S2MM writes the stream to memory (store).
//
//   register    meaning                         value written
//   MM2S_SR     MM2S status register            0x1000: bit 12 IOC_Irq, write 1 to clear the old done interrupt
//   S2MM_SR     S2MM status register            0x1000: bit 12 IOC_Irq, write 1 to clear the old done interrupt
//   MM2S_CR     MM2S control register           0x1: bit 0 RS, run the channel
//   MM2S_SA     MM2S source address             DMA_SRC_ADDR of the slot, where the input is read
//   MM2S_LEN    MM2S transfer length in bytes   DMA_SRC_SIZE of the slot; this write starts the load
//   S2MM_CR     S2MM control register           0x1: bit 0 RS, run the channel
//   S2MM_DA     S2MM destination address        DMA_DES_ADDR of the slot, where the output is written
//   S2MM_LEN    S2MM transfer length in bytes   DMA_DES_SIZE of the slot; this write starts the store
localparam DMA_TASK_RESET_INTR_BEG = 0; // reset the interrupt signal task
localparam DMA_TASK_RESET_INTR_END = 1; // reset the interrupt signal
localparam DMA_TASK_LOAD_TASK_BEG  = 2; // load task begin
localparam DMA_TASK_LOAD_TASK_END  = 4; // load task end
localparam DMA_TASK_STORE_TASK_BEG = 5; // store task begin
localparam DMA_TASK_STORE_TASK_END = 7; // store task end

///////////// task for PR ctrl IP
// pr_ctrl_task is one-hot: two AXI writes to the kernel of the executing region.
//
//   bit         1               0
//   register    ap_ctrl         batch_size
//   offset      0x00            0x10
//   data        1 (ap_start)    AMT_QUERY_PER_ITER
//
//   offset is from PR_IP_ADDR + dfx_exec_region_idx * PR_CTRL_STRIDE, the s_axi_control port of the HLS kernel.
//
//   register    meaning                         value written
//   batch_size  kernel argument, query count    AMT_QUERY_PER_ITER, the queries of one iteration
//   ap_ctrl     HLS block control register      0x1: bit 0 ap_start, the kernel starts and reads its input streams
localparam PR_CTRL_TASK_BATCH_SIZE = 0; // write BATCH_SIZE to IP offset 0x10
localparam PR_CTRL_TASK_AP_START   = 1; // write ap_start (0x01) to IP offset 0x00



/////////////////////////////////////////////
////// STATE MACHINE  ///////////////////////
/////////////////////////////////////////////

/////////////////////////////////////////////
////// BANK 0 MEM  //////////////////////////
/////////////////////////////////////////////
// 0x00 CTRL: a command to the state machines, not stored, no reg
reg [BANK0_STATE_BIT_LEN -1: 0] b0_main_state        ;
reg [BANK0_STATE_BIT_LEN -1: 0] b0_recon_state       ;
reg [BANK0_STATE_BIT_LEN -1: 0] b0_exec_state        ;
reg [BANK1_INDEX_WIDTH   -1: 0] b0_last_session      ;
reg [BANK0_QUERY_BIT_LEN -1: 0] b0_cur_query         ;
reg [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query         ;
reg [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter;
reg [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr       ;
reg [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr        ;
reg                             b0_intr_ena          ;
reg                             b0_intr_status       ;
reg [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf             ;
// 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no reg
/////////////////////////////////////////////
////// BANK 1 MEM  //////////////////////////
/////////////////////////////////////////////


reg  [BANK1_INDEX_WIDTH-1 : 0] b1_read_indexer;

reg [BANK1_DATA_ADDR_WIDTH-1     : 0] b1_dma_src_addr      [BANK1_ROWS-1: 0];
reg [BANK1_DATA_SIZE_WIDTH-1     : 0] b1_dma_src_size      [BANK1_ROWS-1: 0];
reg [BANK1_DATA_ADDR_WIDTH-1     : 0] b1_dma_des_addr      [BANK1_ROWS-1: 0];
reg [BANK1_DATA_SIZE_WIDTH-1     : 0] b1_dma_des_size      [BANK1_ROWS-1: 0];
reg [BANK1_PROFILE_RECON_WIDTH-1 : 0] b1_prof_recon        [BANK1_ROWS-1: 0];
reg [BANK1_PROFILE_EXEC_WIDTH-1  : 0] b1_prof_exec         [BANK1_ROWS-1: 0];
reg [BANK1_RM_SELECT_WIDTH-1     : 0] b1_vs_rm_recon_select[BANK1_ROWS-1: 0];
reg [BANK1_RM_SELECT_WIDTH-1     : 0] b1_vs_rm_exec_select [BANK1_ROWS-1: 0];
reg [BANK1_DATA_POOL_MASK_WIDTH-1: 0] b1_load_mask         [BANK1_ROWS-1: 0];
reg [BANK1_DATA_POOL_MASK_WIDTH-1: 0] b1_store_mask        [BANK1_ROWS-1: 0];
reg [BANK1_DATA_POOL_MASK_WIDTH-1: 0] b1_complete_mask     [BANK1_ROWS-1: 0];
reg [BANK1_INDEX_WIDTH-1         : 0] b1_next_session      [BANK1_ROWS-1: 0];

/////////////////////////////////////////////
////// system wire & register   /////////////
/////////////////////////////////////////////

wire all_sync = (b0_recon_state == STATE_RECON_FIN_SYNC) &&  (b0_exec_state == STATE_EXEC_FIN_SYNC);
wire run_done = (b0_cur_query + b0_amt_query_per_iter) >= b0_amt_query; // true in the last iteration of the run

// slot of a bank 1 access, from the address
//
//   address bit   15 14 | 13 .......... 6 | 5 ...... 2 | 1 0
//   field         bank  | row = slot      | column     | 00
//                         low BANK1_INDEX_WIDTH bits used
wire [BANK1_INDEX_WIDTH-1 :0] b1_read_indexer_val  = b1_read_address_val [ADDR_ROW_LSB +: BANK1_INDEX_WIDTH];
wire [BANK1_INDEX_WIDTH-1 :0] b1_write_indexer_val = b1_write_address_val[ADDR_ROW_LSB +: BANK1_INDEX_WIDTH];

/////////////////////////////////////////////
///////////// reconfiguration ///////////////
/////////////////////////////////////////////
// one-cycle trigger of the DFX Controller, 0 outside main = PROCESS
//
//   output                  state       value
//   dfx_recon_rm_program    REPROG      RECON_SEL
assign dfx_recon_rm_program = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_recon_state == STATE_RECON_REPROG)) ? b1_vs_rm_recon_select_read_val: 0;

// reset of the region being reconfigured. Example: 2 regions with 2 RMs each, RECON_SEL = 0010 (rm_abs_idx 1, region 0):
//
//   dfx_recon_region_nreset   region       1  0         from the DFX Controller, low while it loads the region
//                                          1  0
//   dfx_recon_rm_nreset       rm_abs_idx   3  2  1  0   each RM takes the bit of its region
//                                          1  1  0  0
//   RECON_SEL                              0  0  1  0
//   dfx_recon_target_nreset   (dfx_recon_rm_nreset & RECON_SEL) != 0  =  0, region 0 is loading
wire [BANK1_RM_SELECT_WIDTH-1:0] dfx_recon_rm_nreset; // bit rm_abs_idx: reset of that RM, which is the reset of its region
genvar rm_abs_idx;
generate
    for (rm_abs_idx = 0; rm_abs_idx < BANK1_RM_SELECT_WIDTH; rm_abs_idx = rm_abs_idx + 1) begin : gen_recon_rm_nreset
        assign dfx_recon_rm_nreset[rm_abs_idx] = dfx_recon_region_nreset[region_of_rm(rm_abs_idx)];
    end
endgenerate
wire dfx_recon_target_nreset = (dfx_recon_rm_nreset & b1_vs_rm_recon_select_read_val) != 0; // reset of the region in RECON_SEL

/////////////////////////////////////////////
///////////// execution /////////////////////
/////////////////////////////////////////////
// one-cycle streamer controls, 0 outside main = PROCESS
//
//   output                  state       value
//   dfx_stream_*_reset      CLEAR_MGS   LOAD_MASK and STORE_MASK
//   dfx_stream_*_init       INIT_MGS    LOAD_MASK and STORE_MASK
assign dfx_stream_store_reset = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_exec_state == STATE_EXEC_CLEAR_MGS))      ? b1_store_mask_read_val : 0;
assign dfx_stream_load_reset  = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_exec_state == STATE_EXEC_CLEAR_MGS))      ? b1_load_mask_read_val  : 0;
assign dfx_stream_store_init  = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_exec_state == STATE_EXEC_INITIALIZE_MGS)) ? b1_store_mask_read_val : 0;
assign dfx_stream_load_init   = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_exec_state == STATE_EXEC_INITIALIZE_MGS)) ? b1_load_mask_read_val  : 0;

// region that executes. Example: 2 regions with 2 RMs each, EXEC_SEL = 0100 (rm_abs_idx 2, region 1):
//
//   exec_sel_region_onehot   region of EXEC_SEL, one-hot                        10
//   dfx_exec_region_idx      the same region as a number                         1
//   dfx_exec_region_onehot   exec_sel_region_onehot while main = PROCESS
//                            and exec != SHUTDOWN, else 0                       10
reg [NUM_REGION-1:0] exec_sel_region_onehot;
integer exec_rm_abs_idx;
always @(*) begin
    exec_sel_region_onehot = 0;
    dfx_exec_region_idx    = 0;
    for (exec_rm_abs_idx = 0; exec_rm_abs_idx < BANK1_RM_SELECT_WIDTH; exec_rm_abs_idx = exec_rm_abs_idx + 1) begin
        if (b1_vs_rm_exec_select_read_val[exec_rm_abs_idx]) begin
            exec_sel_region_onehot[region_of_rm(exec_rm_abs_idx)] = 1'b1;
            dfx_exec_region_idx                                   = region_of_rm(exec_rm_abs_idx);
        end
    end
end

assign dfx_exec_region_onehot = ((b0_main_state == STATE_MAIN_PROCESS) && (b0_exec_state != STATE_EXEC_SHUTDOWN)) ?
                                exec_sel_region_onehot : 0;




/////////////////////////////////////////////
////// PROCEDURE   //////////////////////////
/////////////////////////////////////////////

/////////////////////////////////////////////
////// BANK 0 REG  //////////////////////////
/////////////////////////////////////////////
// 0x00 CTRL: write only, no assign
assign b0_main_state_read_val         = b0_main_state;
assign b0_recon_state_read_val        = b0_recon_state;
assign b0_exec_state_read_val         = b0_exec_state;
assign b0_last_session_read_val       = b0_last_session;
assign b0_cur_query_read_val          = b0_cur_query;
assign b0_amt_query_read_val          = b0_amt_query;
assign b0_amt_query_per_iter_read_val = b0_amt_query_per_iter;
assign b0_dma_ip_addr_read_val        = b0_dma_ip_addr;
assign b0_pr_ip_addr_read_val        = b0_pr_ip_addr;
assign b0_intr_ena_read_val           = b0_intr_ena;
assign b0_intr_status_read_val        = b0_intr_status;
assign b0_mperf_read_val              = b0_mperf;
// 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no assign

wire ps_b0_writable = b0_main_state == STATE_MAIN_SHUTDOWN;

always@(posedge clk)begin

// 0x00 CTRL     : a command to the main state machine, not stored
// 0x01 MAIN_STATE, 0x02 RECON_STATE, 0x03 EXEC_STATE: written by the state machines, not here
if (ps_b0_writable && b0_last_session_write_req       )begin b0_last_session       <= b0_last_session_write_val;      end
// 0x05 CUR_QUERY: written by the main state machine, not here
if (ps_b0_writable && b0_amt_query_write_req          )begin b0_amt_query          <= b0_amt_query_write_val;         end
if (ps_b0_writable && b0_amt_query_per_iter_write_req )begin b0_amt_query_per_iter <= b0_amt_query_per_iter_write_val;end
if (ps_b0_writable && b0_dma_ip_addr_write_req        )begin b0_dma_ip_addr        <= b0_dma_ip_addr_write_val;       end
if (ps_b0_writable && b0_pr_ip_addr_write_req         )begin b0_pr_ip_addr         <= b0_pr_ip_addr_write_val;       end

if      (!nreset)                                begin b0_intr_ena <= 0;                     end
else if (ps_b0_writable && b0_intr_ena_write_req)begin b0_intr_ena <= b0_intr_ena_write_val; end

// 0x0B INTR_STATUS: written by the main state machine, not here

//// mperf: PS-writable in SHUTDOWN, free-running while recon or exec engine is active
if      (!nreset)                             begin b0_mperf <= 0;                  end
else if (ps_b0_writable && b0_mperf_write_req)begin b0_mperf <= b0_mperf_write_val; end
else if ((b0_recon_state != STATE_RECON_SHUTDOWN) ||
         (b0_exec_state  != STATE_EXEC_SHUTDOWN ))begin b0_mperf <= b0_mperf + 1;   end

// 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, not written


end




/////////////////////////////////////////////
////// BANK 1 MEM  //////////////////////////
/////////////////////////////////////////////

always@(posedge clk) begin

    /// read the b1 data, typically from ps
    b1_dma_src_addr_read_val       <= b1_dma_src_addr       [b1_read_indexer];
    b1_dma_src_size_read_val       <= b1_dma_src_size       [b1_read_indexer];
    b1_dma_des_addr_read_val       <= b1_dma_des_addr       [b1_read_indexer];
    b1_dma_des_size_read_val       <= b1_dma_des_size       [b1_read_indexer];
    b1_prof_recon_read_val         <= b1_prof_recon         [b1_read_indexer];
    b1_prof_exec_read_val          <= b1_prof_exec          [b1_read_indexer];
    b1_vs_rm_recon_select_read_val <= b1_vs_rm_recon_select [b1_read_indexer];
    b1_vs_rm_exec_select_read_val  <= b1_vs_rm_exec_select  [b1_read_indexer];
    b1_load_mask_read_val          <= b1_load_mask          [b1_read_indexer];
    b1_store_mask_read_val         <= b1_store_mask         [b1_read_indexer];
    b1_complete_mask_read_val      <= b1_complete_mask      [b1_read_indexer];
    b1_next_session_read_val       <= b1_next_session       [b1_read_indexer];

    if (b0_main_state == STATE_MAIN_SHUTDOWN) begin

        /// write the b1 data, typically from ps
        if (b1_dma_src_addr_write_req      ) begin b1_dma_src_addr      [b1_write_indexer_val] <= b1_dma_src_addr_write_val;       end
        if (b1_dma_src_size_write_req      ) begin b1_dma_src_size      [b1_write_indexer_val] <= b1_dma_src_size_write_val;       end
        if (b1_dma_des_addr_write_req      ) begin b1_dma_des_addr      [b1_write_indexer_val] <= b1_dma_des_addr_write_val;       end
        if (b1_dma_des_size_write_req      ) begin b1_dma_des_size      [b1_write_indexer_val] <= b1_dma_des_size_write_val;       end
        if (b1_prof_recon_write_req        ) begin b1_prof_recon        [b1_write_indexer_val] <= b1_prof_recon_write_val;         end
        if (b1_prof_exec_write_req         ) begin b1_prof_exec         [b1_write_indexer_val] <= b1_prof_exec_write_val;          end
        if (b1_vs_rm_recon_select_write_req) begin b1_vs_rm_recon_select[b1_write_indexer_val] <= b1_vs_rm_recon_select_write_val; end
        if (b1_vs_rm_exec_select_write_req ) begin b1_vs_rm_exec_select [b1_write_indexer_val] <= b1_vs_rm_exec_select_write_val;  end
        if (b1_load_mask_write_req         ) begin b1_load_mask         [b1_write_indexer_val] <= b1_load_mask_write_val;          end
        if (b1_store_mask_write_req        ) begin b1_store_mask        [b1_write_indexer_val] <= b1_store_mask_write_val;         end
        if (b1_complete_mask_write_req     ) begin b1_complete_mask     [b1_write_indexer_val] <= b1_complete_mask_write_val;      end
        if (b1_next_session_write_req      ) begin b1_next_session      [b1_write_indexer_val] <= b1_next_session_write_val;       end

    end else if (b0_main_state == STATE_MAIN_PROCESS) begin

        // 0x0 DMA_SRC_ADDR, 0x2 DMA_DES_ADDR: advanced in PRE_SHUTDOWN below
        // 0x1 DMA_SRC_SIZE, 0x3 DMA_DES_SIZE: written by the processor only
        //// partial update recon profiler
        if ( (b0_recon_state == STATE_RECON_REPROG      ) |
             (b0_recon_state == STATE_RECON_W4SLAVERESET) |
             (b0_recon_state == STATE_RECON_W4SLAVEOP   )
        )begin
            b1_prof_recon[b1_read_indexer]    <= b1_prof_recon[b1_read_indexer] + 1;
        end
        //// partial update exec profiler
        if (    (b0_exec_state == STATE_EXEC_INITIALIZE_PR_CTRL)     |
                (b0_exec_state == STATE_EXEC_PR_CTRL_REQ_SKIP_CHECK) |
                (b0_exec_state == STATE_EXEC_CLEAR_MGS)              |
                (b0_exec_state == STATE_EXEC_INITIALIZE_MGS)         |
                (b0_exec_state == STATE_EXEC_INITIALIZE_DMA)         |
                (b0_exec_state == STATE_EXEC_SET_DMA_LOAD)           |
                (b0_exec_state == STATE_EXEC_SET_DMA_STORE)          |
                (b0_exec_state == STATE_EXEC_TRIGGERING)             |
                (b0_exec_state == STATE_EXEC_WAIT4FIN)            )begin

           b1_prof_exec[b1_read_indexer] <= b1_prof_exec[b1_read_indexer] + 1;
        end

        // 0x6 RECON_SEL, 0x7 EXEC_SEL, 0x8 LOAD_MASK, 0x9 STORE_MASK: written by the processor only

        // store done bits by exec state. Streamer bits are one-cycle pulses. Bit 0 is the DMA S2MM interrupt,
        // a level that stays high from the last DMA store until INIT_DMA clears it.
        //
        //   exec state         0-2   3 CLEAR_MGS   4-7 INIT_MGS..SET_DMA_STORE   8-9 TRIGGERING, WAIT4FIN   10
        //   bit 0, DMA         -     mask <- 0     -                             yes                        -
        //   bit s, streamer    -     mask <- 0     yes                           yes                        -
        case (b0_exec_state)
            STATE_EXEC_CLEAR_MGS        : begin b1_complete_mask[b1_read_indexer] <= 0;                                                                end
            STATE_EXEC_INITIALIZE_MGS   ,
            STATE_EXEC_INITIALIZE_DMA   ,
            STATE_EXEC_SET_DMA_LOAD     ,
            STATE_EXEC_SET_DMA_STORE    : begin b1_complete_mask[b1_read_indexer] <= b1_complete_mask[b1_read_indexer] | ((dfx_stream_fin >> 1) << 1); end
            STATE_EXEC_TRIGGERING       ,
            STATE_EXEC_WAIT4FIN         : begin b1_complete_mask[b1_read_indexer] <= b1_complete_mask[b1_read_indexer] | dfx_stream_fin;               end
            default                     : begin end
        endcase

        // 0xB NEXT: written by the processor only

    end else if (b0_main_state == STATE_MAIN_PRE_SHUTDOWN)begin
        b1_dma_src_addr[b1_read_indexer] <= b1_dma_src_addr_read_val + b1_dma_src_size_read_val;
        b1_dma_des_addr[b1_read_indexer] <= b1_dma_des_addr_read_val + b1_dma_des_size_read_val;
        // other columns: not changed in PRE_SHUTDOWN
    end
end



// one slot on the clock, not to scale (on the KV260 recon takes about 700 000 cycles, exec about 6 400)
//
//   main    PROCESS .............................................................. | PRE_SHUTDOWN | PROCESS ...
//   recon   0 | 1 | 2 | 3 W4SLAVEOP, bitstream loading ...... | 4 FIN_SYNC ....... | 0            | 0 | 1 ...
//   exec    0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 FIN_SYNC .................. | 0            | 0 | 1 ...
//                                                                                  ^ all_sync: all three move on this edge
//
//   PRE_SHUTDOWN lasts one cycle. Recon and exec start again one cycle after main is back in PROCESS,
//   when the bank 1 fields of the new slot are latched.
always@( posedge clk) begin

    // main state
    // we set these registers
    //b0_main_state, b0_cur_query, b0_intr_status, b1_read_indexer
    if (~nreset)begin
        b0_main_state   <= STATE_MAIN_SHUTDOWN;
        b0_cur_query    <= 0;
        b0_intr_status  <= 0;
        b1_read_indexer <= 0;
    end else if (b0_control_cmd_write_req) begin
        //  master command from PS
        case(b0_control_cmd_write_val)
            CTRL_CLEAR: begin
                b0_main_state   <= STATE_MAIN_SHUTDOWN;
                b0_cur_query    <= 0;
                b1_read_indexer <= 0;
            end
            CTRL_SHUTDOWN: begin
                b0_main_state  <= STATE_MAIN_SHUTDOWN; // we don't reset recon and exec state due to debuggability
            end
            CTRL_START: begin
                b0_main_state   <= STATE_MAIN_PROCESS;
                b0_cur_query    <= 0;
                b0_intr_status  <= 0;
                b1_read_indexer <= 0;
            end
        endcase
    end else begin
        case(b0_main_state)
            STATE_MAIN_SHUTDOWN:begin
                b0_cur_query <= 0;
                if (b1_read_indexer_req)begin
                    b1_read_indexer <= b1_read_indexer_val;
                end
            end
            STATE_MAIN_PROCESS:begin
                if (all_sync)begin
                    b0_main_state <= STATE_MAIN_PRE_SHUTDOWN;
                end
            end
            STATE_MAIN_PRE_SHUTDOWN: begin // it is supposed to have only one cycle
                b0_main_state <= STATE_MAIN_PROCESS;
                if (b0_last_session_read_val == b1_read_indexer) begin   /// each batch is finish
                    //// auto restart if amt query is not fin yet
                    if (run_done)                begin b0_main_state  <= STATE_MAIN_SHUTDOWN;                  end
                                                       b0_cur_query   <= b0_cur_query + b0_amt_query_per_iter;
                    if (run_done && b0_intr_ena) begin b0_intr_status <= 1;                                    end
                end
                b1_read_indexer <= b1_next_session_read_val; // nonblocking: the LAST_SESSION test above still sees the current slot
            end


        endcase


    end

    // recon state
    // we set only b0_recon_state
    if (~nreset)begin
        b0_recon_state  <= STATE_RECON_SHUTDOWN;
    end else if (b0_control_cmd_write_req && ((b0_control_cmd_write_val == CTRL_CLEAR) ||
                                              (b0_control_cmd_write_val == CTRL_START))) begin
        b0_recon_state  <= STATE_RECON_SHUTDOWN;
    end else begin
        case (b0_recon_state)
            STATE_RECON_SHUTDOWN: begin
                if (b0_main_state == STATE_MAIN_PROCESS)begin // main start we then start
                    b0_recon_state <= STATE_RECON_REPROG;
                end
            end
            STATE_RECON_REPROG      : begin // data from bank 1 is ready from this state
                b0_recon_state <= STATE_RECON_W4SLAVERESET;
                if (b1_vs_rm_recon_select_read_val == 0) begin
                    b0_recon_state <= STATE_RECON_FIN_SYNC;
                end
            end
            STATE_RECON_W4SLAVERESET: begin
                if (~dfx_recon_target_nreset) begin
                    b0_recon_state <= STATE_RECON_W4SLAVEOP;
                end
            end
            STATE_RECON_W4SLAVEOP   : begin
                if (dfx_recon_target_nreset) begin
                    b0_recon_state <= STATE_RECON_FIN_SYNC;
                end
             end
            STATE_RECON_FIN_SYNC    : begin
                if (all_sync)begin b0_recon_state <= STATE_RECON_SHUTDOWN; end
            end
        endcase
    end

    // exec state
    /// we set these registers
    /// b0_exec_state, dma_init_task, pr_ctrl_task

    if (~nreset)begin
        b0_exec_state <= STATE_EXEC_SHUTDOWN;
        dma_init_task <= 0;
        pr_ctrl_task  <= 0;
    end else if (b0_control_cmd_write_req && ((b0_control_cmd_write_val == CTRL_CLEAR) ||
                                              (b0_control_cmd_write_val == CTRL_START))) begin
        b0_exec_state <= STATE_EXEC_SHUTDOWN;
        dma_init_task <= 0;
        pr_ctrl_task  <= 0;
    end else begin
        case (b0_exec_state)
            STATE_EXEC_SHUTDOWN: begin
                if (b0_main_state == STATE_MAIN_PROCESS)begin // main start we then start
                    b0_exec_state <= STATE_EXEC_PR_CTRL_REQ_SKIP_CHECK;
                end
            end
            STATE_EXEC_PR_CTRL_REQ_SKIP_CHECK: begin // bank 1 data ready here
                if (b1_vs_rm_exec_select_read_val == 0) begin
                    b0_exec_state <= STATE_EXEC_FIN_SYNC;
                end else begin
                    b0_exec_state   <= STATE_EXEC_INITIALIZE_PR_CTRL;
                    pr_ctrl_task    <= 1;
                end
            end
            STATE_EXEC_INITIALIZE_PR_CTRL: begin
                if (pr_ctrl_fin_task[PR_CTRL_TASK_AP_START]) begin
                     b0_exec_state <= STATE_EXEC_CLEAR_MGS;
                     pr_ctrl_task <= 0;
                end else if (pr_ctrl_fin_task != 0) begin
                     pr_ctrl_task <= pr_ctrl_task << 1;
                end
            end
            STATE_EXEC_CLEAR_MGS: begin
                b0_exec_state <= STATE_EXEC_INITIALIZE_MGS;
            end
            STATE_EXEC_INITIALIZE_MGS: begin
                b0_exec_state <= STATE_EXEC_INITIALIZE_DMA;
                dma_init_task <= 1;
            end
            STATE_EXEC_INITIALIZE_DMA: begin
                if (dma_fin_task[DMA_TASK_RESET_INTR_END])begin
                    if (b1_load_mask_read_val[0])begin
                        b0_exec_state <= STATE_EXEC_SET_DMA_LOAD;
                        dma_init_task <= 1 << DMA_TASK_LOAD_TASK_BEG;
                    end else if (b1_store_mask_read_val[0]) begin
                        b0_exec_state <= STATE_EXEC_SET_DMA_STORE;
                        dma_init_task <= 1 << DMA_TASK_STORE_TASK_BEG;
                    end else begin
                        b0_exec_state <= STATE_EXEC_TRIGGERING;
                        dma_init_task <= 0;
                    end
                end else if (dma_fin_task != 0) begin
                    dma_init_task <= dma_init_task << 1;
                end
            end
            STATE_EXEC_SET_DMA_LOAD: begin
                if (dma_fin_task[DMA_TASK_LOAD_TASK_END])begin
                    if(b1_store_mask_read_val[0]) begin
                        b0_exec_state <= STATE_EXEC_SET_DMA_STORE;
                        dma_init_task <= 1 << DMA_TASK_STORE_TASK_BEG;
                    end else begin
                        b0_exec_state <= STATE_EXEC_TRIGGERING;
                        dma_init_task <= 0;
                    end
                end else if (dma_fin_task != 0) begin
                    dma_init_task <= dma_init_task << 1;
                end
            end
            STATE_EXEC_SET_DMA_STORE: begin
                if (dma_fin_task[DMA_TASK_STORE_TASK_END])begin
                    b0_exec_state <= STATE_EXEC_TRIGGERING;
                    dma_init_task <= 0;
                end else if (dma_fin_task != 0) begin
                    dma_init_task <= dma_init_task << 1;
                end
            end
            STATE_EXEC_TRIGGERING: begin
                b0_exec_state <= STATE_EXEC_WAIT4FIN;
            end
            STATE_EXEC_WAIT4FIN: begin
                if (b1_store_mask_read_val == b1_complete_mask_read_val) begin
                     b0_exec_state <= STATE_EXEC_FIN_SYNC;
                end
            end
            STATE_EXEC_FIN_SYNC: begin
                if (all_sync)begin b0_exec_state <= STATE_EXEC_SHUTDOWN; end
            end
        endcase
    end
end



endmodule
