// SPDX-License-Identifier: Apache-2.0
// Based on the DFX4ML project by Tanawin, relicensed under Apache-2.0 for hls4ml.
// DFX Manager. The processor programs it through S_AXI; it drives the DMA and the kernels through M_AXI.
//
// Register address (byte offset in the DFX Manager range):
//
//   bit   15 14 | 13 ............ 6 | 5 ...... 2 | 1 0
//         bank  |       row         |   column   |  00
//
// Bank 0 (0x0000): run state, column 0. W = writable while the main state is SHUTDOWN, R = read only.
//
//   row    offset   name                 access  meaning
//   0x00   0x000    CTRL                 W       0 clear, 1 shutdown, 2 start
//   0x01   0x040    MAIN_STATE           R       0 shutdown, 1 process, 2 pre-shutdown
//   0x02   0x080    RECON_STATE          R       reconfiguration engine state
//   0x03   0x0C0    EXEC_STATE           R       execution engine state
//   0x04   0x100    LAST_SESSION         RW      slot that ends an iteration
//   0x05   0x140    CUR_QUERY            R       queries done so far
//   0x06   0x180    AMT_QUERY            RW      queries of the whole run
//   0x07   0x1C0    AMT_QUERY_PER_ITER   RW      queries per iteration, also the kernel batch_size
//   0x08   0x200    DMA_IP_ADDR          RW      address of the AXI DMA, seen from M_AXI
//   0x09   0x240    PR_IP_ADDR           RW      address of the kernel control of region 0, seen from M_AXI
//   0x0A   0x280    INTR_ENA             RW      raise dfx_intr when the run ends
//   0x0B   0x2C0    INTR_STATUS          R       the run has ended
//   0x0C   0x300    MPERF                RW      cycles with an engine active
//   0x0D   0x340    NUM_REGION           R       NUM_REGION
//   0x10+r 0x400+r*0x40  RM_COUNT[r]     R       RM count of region r, r < NUM_REGION
//
// Bank 1 (0x4000): slot table, one row per slot, offset 0x4000 + slot*0x40 + column*4.
//
//   column  offset  name            meaning
//   0x0     0x00    DMA_SRC_ADDR    DMA input address, advances by DMA_SRC_SIZE after each iteration
//   0x1     0x04    DMA_SRC_SIZE    DMA input bytes per iteration
//   0x2     0x08    DMA_DES_ADDR    DMA output address, advances by DMA_DES_SIZE after each iteration
//   0x3     0x0C    DMA_DES_SIZE    DMA output bytes per iteration
//   0x4     0x10    PROF_RECON      cycles of reconfiguration in this slot (counts up)
//   0x5     0x14    PROF_EXEC       cycles of execution in this slot (counts up)
//   0x6     0x18    RECON_SEL       one-hot RM select bit to load, 0 = none
//   0x7     0x1C    EXEC_SEL        one-hot RM select bit to execute, 0 = none
//   0x8     0x20    LOAD_MASK       streamers that load into the executing region, bit 0 = DMA
//   0x9     0x24    STORE_MASK      streamers that store from the executing region, bit 0 = DMA
//   0xA     0x28    COMPLETE_MASK   stores that finished in this slot (set by hardware)
//   0xB     0x2C    NEXT            next slot
module DFX_Mng #(
    // ADDRESS & DATA
    parameter GLOB_ADDR_WIDTH        = 32, // Address width for AXI interface
    parameter GLOB_DATA_WIDTH        = 32, // Data width for AXI interface
    // REGISTER ADDRESS FIELDS: offset = bank | row | column | 2'b00
    parameter ADDR_BANK_LSB          = 14, parameter ADDR_BANK_WIDTH = 2, // bank 0 run state, bank 1 slot table
    parameter ADDR_ROW_LSB           =  6, parameter ADDR_ROW_WIDTH  = 8, // bank 0 register, bank 1 slot
    parameter ADDR_COL_LSB           =  2, parameter ADDR_COL_WIDTH  = 4, // bank 1 field
    parameter NUM_REGION             =  2,
    parameter [8*32-1:0] RM_COUNT    = {8'd2, 8'd2}, // RM count of each region, 8 bits per region, region 0 low
    parameter PR_CTRL_STRIDE         = 32'h0001_0000,
    // BANK 0
    parameter BANK0_CONTROL_WIDTH = 4,
    parameter BANK0_STATE_BIT_LEN = 4,
    parameter BANK0_QUERY_BIT_LEN = 32,
    // BANK 1
    parameter BANK1_INDEX_WIDTH          =  3, // 2 ^ 2 = 4 slots
    parameter BANK1_DATA_ADDR_WIDTH      = 32, // <---- DATA FROM DMA START ADDR
    parameter BANK1_DATA_SIZE_WIDTH      = 26,
    parameter BANK1_RM_SELECT_WIDTH      =  4, // total RMs of all regions, the sum of RM_COUNT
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
input  wire nreset,

// ==========================================
// AXI-LITE (connect with processor) ========
// ==========================================

// Read Address Channel
input  wire [GLOB_ADDR_WIDTH-1:0]      S_AXI_ARADDR,
input  wire                            S_AXI_ARVALID,
output wire                            S_AXI_ARREADY,
// Read Data Channel
output wire [GLOB_DATA_WIDTH-1:0]      S_AXI_RDATA, ////// read data output acctually it is a reg
output wire [1:0]                      S_AXI_RRESP,
output wire                            S_AXI_RVALID,
input  wire                            S_AXI_RREADY,
// Write Address Channel
input  wire [GLOB_ADDR_WIDTH-1:0]      S_AXI_AWADDR,
input  wire                            S_AXI_AWVALID,
output wire                            S_AXI_AWREADY,
// Write Data Channel
input  wire [GLOB_DATA_WIDTH    -1:0]  S_AXI_WDATA,
input  wire [(GLOB_DATA_WIDTH/8)-1:0]  S_AXI_WSTRB,
input  wire                            S_AXI_WVALID,
output wire                            S_AXI_WREADY,
// Write Resp Channel
output wire [1:0]                      S_AXI_BRESP,
output wire                            S_AXI_BVALID,
input  wire                            S_AXI_BREADY,

// ==========================================
// AXI-LITE (connect with DMA IP + kernel) ==
// ==========================================

// Read Address Channel
output  wire [GLOB_ADDR_WIDTH-1:0]    M_AXI_ARADDR,
output  wire                          M_AXI_ARVALID,
input   wire                          M_AXI_ARREADY,
// Read Data Channel
input   wire  [GLOB_ADDR_WIDTH-1:0]   M_AXI_RDATA, ////// read data output acctually it is a reg
input   wire  [1:0]                   M_AXI_RRESP,
input   wire                          M_AXI_RVALID,
output  wire                          M_AXI_RREADY,
// Write Address Channel
output  wire [GLOB_ADDR_WIDTH-1:0]    M_AXI_AWADDR, ///// actually it is wire
output  wire                          M_AXI_AWVALID,
input   wire                          M_AXI_AWREADY,
// Write Data Channel
output  wire[GLOB_DATA_WIDTH-1:0]     M_AXI_WDATA, ///// actually it is wire
output  wire[(GLOB_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
output  wire                          M_AXI_WVALID,
input   wire                          M_AXI_WREADY,
// Write Resp Channel
input  wire [1:0]                     M_AXI_BRESP,
input  wire                           M_AXI_BVALID,
output wire                           M_AXI_BREADY,

// ==========================================
// DFX CTRL                       ===========
// ==========================================

output wire[BANK1_RM_SELECT_WIDTH     -1: 0] dfx_recon_rm_program   , /// former slaveReprog
input  wire[NUM_REGION                -1: 0] dfx_recon_region_nreset, /// former nslaveReset
output wire[NUM_REGION                -1: 0] dfx_exec_region_onehot ,

output wire                                  dfx_intr,

// ==========================================
// DFX STREAMER Control
// ==========================================

output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_store_reset,
output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_load_reset,
output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_store_init,
output wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_load_init,

input  wire[BANK1_DATA_POOL_MASK_WIDTH-1: 0] dfx_stream_fin,

// ========================================================
// DFX STREAMER Control (Declare here for debuggin purpose)
// ========================================================

output wire[DMA_INIT_TASK_CNT  -1:0]    dma_init_task,
output wire[DMA_INIT_TASK_CNT  -1:0]    dma_fin_task,

output wire[PR_CTRL_TASK_CNT   -1:0]    pr_ctrl_task,
output wire[PR_CTRL_TASK_CNT   -1:0]    pr_ctrl_fin_task

);

/////////////////////////////////////////////////
/////// INTERNAL WIRING IN CORE PERSPECTIVE  ////
/////////////////////////////////////////////////

/////////////////////////////////////////////////
//////// BANK 0 READ ////////////////////////////
/////////////////////////////////////////////////
// 0x00 CTRL       : write only, no wire
wire [BANK0_STATE_BIT_LEN -1: 0] b0_main_state_read_val;
wire [BANK0_STATE_BIT_LEN -1: 0] b0_recon_state_read_val;
wire [BANK0_STATE_BIT_LEN -1: 0] b0_exec_state_read_val;
wire [BANK1_INDEX_WIDTH   -1: 0] b0_last_session_read_val;
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_cur_query_read_val;
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_read_val;
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter_read_val;
wire [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr_read_val;
wire [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr_read_val;
wire                             b0_intr_ena_read_val;
wire                             b0_intr_status_read_val; assign dfx_intr = b0_intr_status_read_val;
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf_read_val;
// 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no wire

/////////////////////////////////////////////////
//////// BANK 0 WRITE ///////////////////////////
/////////////////////////////////////////////////

wire [BANK0_CONTROL_WIDTH -1: 0] b0_control_cmd_write_val        ; wire b0_control_cmd_write_req       ;
// 0x01 MAIN_STATE : read only, no wire
// 0x02 RECON_STATE: read only, no wire
// 0x03 EXEC_STATE : read only, no wire
wire [BANK1_INDEX_WIDTH   -1: 0] b0_last_session_write_val       ; wire b0_last_session_write_req      ;
// 0x05 CUR_QUERY  : read only, no wire
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_write_val          ; wire b0_amt_query_write_req         ;
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_amt_query_per_iter_write_val ; wire b0_amt_query_per_iter_write_req;
wire [GLOB_ADDR_WIDTH     -1: 0] b0_dma_ip_addr_write_val        ; wire b0_dma_ip_addr_write_req       ;
wire [GLOB_ADDR_WIDTH     -1: 0] b0_pr_ip_addr_write_val         ; wire b0_pr_ip_addr_write_req        ;
wire                             b0_intr_ena_write_val           ; wire b0_intr_ena_write_req          ;
// 0x0B INTR_STATUS: read only, no wire
wire [BANK0_QUERY_BIT_LEN -1: 0] b0_mperf_write_val              ; wire b0_mperf_write_req             ;
// 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no wire

/////////////////////////////////////////////////
//////// BANK 1 READ ////////////////////////////
/////////////////////////////////////////////////
wire                         b1_read_indexer_req;
wire [GLOB_ADDR_WIDTH -1: 0] b1_read_address_val;

wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_src_addr_read_val       ;
wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_src_size_read_val       ;
wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_des_addr_read_val       ;
wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_des_size_read_val       ;
wire [BANK1_PROFILE_RECON_WIDTH   -1: 0] b1_prof_recon_read_val         ;
wire [BANK1_PROFILE_EXEC_WIDTH    -1: 0] b1_prof_exec_read_val          ;
wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_recon_select_read_val ;
wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_exec_select_read_val  ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_load_mask_read_val          ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_store_mask_read_val         ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_complete_mask_read_val      ;
wire [BANK1_INDEX_WIDTH           -1: 0] b1_next_session_read_val       ;

/////////////////////////////////////////////////
//////////// BANK 1 WRITE ///////////////////////
/////////////////////////////////////////////////

wire [GLOB_ADDR_WIDTH-1             : 0] b1_write_address_val;

wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_src_addr_write_val      ; wire  b1_dma_src_addr_write_req      ;
wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_src_size_write_val      ; wire  b1_dma_src_size_write_req      ;
wire [BANK1_DATA_ADDR_WIDTH       -1: 0] b1_dma_des_addr_write_val      ; wire  b1_dma_des_addr_write_req      ;
wire [BANK1_DATA_SIZE_WIDTH       -1: 0] b1_dma_des_size_write_val      ; wire  b1_dma_des_size_write_req      ;
wire [BANK1_PROFILE_RECON_WIDTH   -1: 0] b1_prof_recon_write_val        ; wire  b1_prof_recon_write_req        ;
wire [BANK1_PROFILE_EXEC_WIDTH    -1: 0] b1_prof_exec_write_val         ; wire  b1_prof_exec_write_req         ;
wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_recon_select_write_val; wire  b1_vs_rm_recon_select_write_req;
wire [BANK1_RM_SELECT_WIDTH       -1: 0] b1_vs_rm_exec_select_write_val ; wire  b1_vs_rm_exec_select_write_req ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_load_mask_write_val         ; wire  b1_load_mask_write_req         ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_store_mask_write_val        ; wire  b1_store_mask_write_req        ;
wire [BANK1_DATA_POOL_MASK_WIDTH  -1: 0] b1_complete_mask_write_val     ; wire  b1_complete_mask_write_req     ;
wire [BANK1_INDEX_WIDTH           -1: 0] b1_next_session_write_val      ; wire  b1_next_session_write_req      ;


/////////////////////////////////////////////////////////////
/////////// DFX MANAGER CORE ////////////////////////////////
wire [7:0] dfx_exec_region_idx;
/////////////////////////////////////////////////////////////

DFX_Mng_Core #(
        .GLOB_ADDR_WIDTH           (GLOB_ADDR_WIDTH           ),
        .GLOB_DATA_WIDTH           (GLOB_DATA_WIDTH           ),
        .ADDR_BANK_LSB             (ADDR_BANK_LSB             ),
        .ADDR_BANK_WIDTH           (ADDR_BANK_WIDTH           ),
        .ADDR_ROW_LSB              (ADDR_ROW_LSB              ),
        .ADDR_ROW_WIDTH            (ADDR_ROW_WIDTH            ),
        .ADDR_COL_LSB              (ADDR_COL_LSB              ),
        .ADDR_COL_WIDTH            (ADDR_COL_WIDTH            ),
        .BANK0_CONTROL_WIDTH       (BANK0_CONTROL_WIDTH       ),
        .BANK0_STATE_BIT_LEN       (BANK0_STATE_BIT_LEN       ),
        .BANK0_QUERY_BIT_LEN       (BANK0_QUERY_BIT_LEN       ),
        .BANK1_INDEX_WIDTH         (BANK1_INDEX_WIDTH         ),
        .BANK1_DATA_ADDR_WIDTH     (BANK1_DATA_ADDR_WIDTH     ),
        .BANK1_DATA_SIZE_WIDTH     (BANK1_DATA_SIZE_WIDTH     ),
        .BANK1_RM_SELECT_WIDTH     (BANK1_RM_SELECT_WIDTH     ),
        .BANK1_PROFILE_RECON_WIDTH (BANK1_PROFILE_RECON_WIDTH ),
        .BANK1_PROFILE_EXEC_WIDTH  (BANK1_PROFILE_EXEC_WIDTH  ),
        .BANK1_DATA_POOL_MASK_WIDTH(BANK1_DATA_POOL_MASK_WIDTH),
        .DMA_INIT_TASK_CNT         (DMA_INIT_TASK_CNT         ),
        .DMA_EXEC_TASK_CNT         (DMA_EXEC_TASK_CNT         ),
        .PR_CTRL_TASK_CNT          (PR_CTRL_TASK_CNT          ),
        .NUM_REGION                (NUM_REGION                ),
        .RM_COUNT                  (RM_COUNT                  )
    ) dfx_mng_core (
        .clk   (clk   ),
        .nreset(nreset),
        //////// BANK 0 READ
        // 0x00 CTRL       : write only, no connection
        .b0_main_state_read_val        (b0_main_state_read_val        ),
        .b0_recon_state_read_val       (b0_recon_state_read_val       ),
        .b0_exec_state_read_val        (b0_exec_state_read_val        ),
        .b0_last_session_read_val      (b0_last_session_read_val      ),
        .b0_cur_query_read_val         (b0_cur_query_read_val         ),
        .b0_amt_query_read_val         (b0_amt_query_read_val         ),
        .b0_amt_query_per_iter_read_val(b0_amt_query_per_iter_read_val),
        .b0_dma_ip_addr_read_val       (b0_dma_ip_addr_read_val       ),
        .b0_pr_ip_addr_read_val        (b0_pr_ip_addr_read_val        ),
        .b0_intr_ena_read_val          (b0_intr_ena_read_val          ),
        .b0_intr_status_read_val       (b0_intr_status_read_val       ),
        .b0_mperf_read_val             (b0_mperf_read_val             ),
        // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no connection
        //////// BANK 0 WRITE
        .b0_control_cmd_write_val       (b0_control_cmd_write_val       ), .b0_control_cmd_write_req       (b0_control_cmd_write_req       ),
        // 0x01 MAIN_STATE : read only, no connection
        // 0x02 RECON_STATE: read only, no connection
        // 0x03 EXEC_STATE : read only, no connection
        .b0_last_session_write_val      (b0_last_session_write_val      ), .b0_last_session_write_req      (b0_last_session_write_req      ),
        // 0x05 CUR_QUERY  : read only, no connection
        .b0_amt_query_write_val         (b0_amt_query_write_val         ), .b0_amt_query_write_req         (b0_amt_query_write_req         ),
        .b0_amt_query_per_iter_write_val(b0_amt_query_per_iter_write_val), .b0_amt_query_per_iter_write_req(b0_amt_query_per_iter_write_req),
        .b0_dma_ip_addr_write_val       (b0_dma_ip_addr_write_val       ), .b0_dma_ip_addr_write_req       (b0_dma_ip_addr_write_req       ),
        .b0_pr_ip_addr_write_val        (b0_pr_ip_addr_write_val        ), .b0_pr_ip_addr_write_req        (b0_pr_ip_addr_write_req        ),
        .b0_intr_ena_write_val          (b0_intr_ena_write_val          ), .b0_intr_ena_write_req          (b0_intr_ena_write_req          ),
        // 0x0B INTR_STATUS: read only, no connection
        .b0_mperf_write_val             (b0_mperf_write_val             ), .b0_mperf_write_req             (b0_mperf_write_req             ),
        // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no connection

        //////// BANK 1 READ
        .b1_read_indexer_req(b1_read_indexer_req),
        .b1_read_address_val(b1_read_address_val),

        .b1_dma_src_addr_read_val      (b1_dma_src_addr_read_val      ),
        .b1_dma_src_size_read_val      (b1_dma_src_size_read_val      ),
        .b1_dma_des_addr_read_val      (b1_dma_des_addr_read_val      ),
        .b1_dma_des_size_read_val      (b1_dma_des_size_read_val      ),
        .b1_prof_recon_read_val        (b1_prof_recon_read_val        ),
        .b1_prof_exec_read_val         (b1_prof_exec_read_val         ),
        .b1_vs_rm_recon_select_read_val(b1_vs_rm_recon_select_read_val),
        .b1_vs_rm_exec_select_read_val (b1_vs_rm_exec_select_read_val ),
        .b1_load_mask_read_val         (b1_load_mask_read_val         ),
        .b1_store_mask_read_val        (b1_store_mask_read_val        ),
        .b1_complete_mask_read_val     (b1_complete_mask_read_val     ),
        .b1_next_session_read_val      (b1_next_session_read_val      ),

        //////////// BANK 1 WRITE
        .b1_write_address_val(b1_write_address_val),

        .b1_dma_src_addr_write_val      (b1_dma_src_addr_write_val      ), .b1_dma_src_addr_write_req      (b1_dma_src_addr_write_req      ),
        .b1_dma_src_size_write_val      (b1_dma_src_size_write_val      ), .b1_dma_src_size_write_req      (b1_dma_src_size_write_req      ),
        .b1_dma_des_addr_write_val      (b1_dma_des_addr_write_val      ), .b1_dma_des_addr_write_req      (b1_dma_des_addr_write_req      ),
        .b1_dma_des_size_write_val      (b1_dma_des_size_write_val      ), .b1_dma_des_size_write_req      (b1_dma_des_size_write_req      ),
        .b1_prof_recon_write_val        (b1_prof_recon_write_val        ), .b1_prof_recon_write_req        (b1_prof_recon_write_req        ),
        .b1_prof_exec_write_val         (b1_prof_exec_write_val         ), .b1_prof_exec_write_req         (b1_prof_exec_write_req         ),
        .b1_vs_rm_recon_select_write_val(b1_vs_rm_recon_select_write_val), .b1_vs_rm_recon_select_write_req(b1_vs_rm_recon_select_write_req),
        .b1_vs_rm_exec_select_write_val (b1_vs_rm_exec_select_write_val ), .b1_vs_rm_exec_select_write_req (b1_vs_rm_exec_select_write_req ),
        .b1_load_mask_write_val         (b1_load_mask_write_val         ), .b1_load_mask_write_req         (b1_load_mask_write_req         ),
        .b1_store_mask_write_val        (b1_store_mask_write_val        ), .b1_store_mask_write_req        (b1_store_mask_write_req        ),
        .b1_complete_mask_write_val     (b1_complete_mask_write_val     ), .b1_complete_mask_write_req     (b1_complete_mask_write_req     ),
        .b1_next_session_write_val      (b1_next_session_write_val      ), .b1_next_session_write_req      (b1_next_session_write_req      ),

        //////////// DMA and PR ctrl
        .dma_init_task(dma_init_task),
        .dma_fin_task (dma_fin_task ),

        .pr_ctrl_task    (pr_ctrl_task    ),
        .pr_ctrl_fin_task(pr_ctrl_fin_task),

        //////////// MGS Communication
        .dfx_stream_store_reset(dfx_stream_store_reset),
        .dfx_stream_load_reset (dfx_stream_load_reset ),
        .dfx_stream_store_init (dfx_stream_store_init ),
        .dfx_stream_load_init  (dfx_stream_load_init  ),

        .dfx_stream_fin(dfx_stream_fin),

        //////////// DFX Ctrl
        .dfx_recon_rm_program   (dfx_recon_rm_program   ),
        .dfx_recon_region_nreset(dfx_recon_region_nreset),
        .dfx_exec_region_onehot (dfx_exec_region_onehot ),
        .dfx_exec_region_idx    (dfx_exec_region_idx    )

    );


/////////////////////////////////////////////////////////////
/////////// AXI LITE MASTER  ////////////////////////////////
/////////////////////////////////////////////////////////////

DFX_Mng_Dma_Kernel_Read #(
        .GLOB_ADDR_WIDTH(GLOB_ADDR_WIDTH),
        .GLOB_DATA_WIDTH(GLOB_DATA_WIDTH)
    ) dma_kernel_read (
        .clk   (clk   ),
        .nreset(nreset),

        // Read Address Channel
        .M_AXI_ARADDR (M_AXI_ARADDR ),
        .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY),

        // Read Data Channel
        .M_AXI_RDATA (M_AXI_RDATA ), ////// read data output acctually it is a reg
        .M_AXI_RRESP (M_AXI_RRESP ),
        .M_AXI_RVALID(M_AXI_RVALID),
        .M_AXI_RREADY(M_AXI_RREADY)
    );

DFX_Mng_Dma_Kernel_Write #(
        .GLOB_ADDR_WIDTH           (GLOB_ADDR_WIDTH           ),
        .GLOB_DATA_WIDTH           (GLOB_DATA_WIDTH           ),
        .BANK0_QUERY_BIT_LEN       (BANK0_QUERY_BIT_LEN       ),
        .BANK1_INDEX_WIDTH         (BANK1_INDEX_WIDTH         ),
        .BANK1_DATA_ADDR_WIDTH     (BANK1_DATA_ADDR_WIDTH     ),
        .BANK1_DATA_SIZE_WIDTH     (BANK1_DATA_SIZE_WIDTH     ),
        .BANK1_RM_SELECT_WIDTH     (BANK1_RM_SELECT_WIDTH     ),
        .BANK1_PROFILE_RECON_WIDTH (BANK1_PROFILE_RECON_WIDTH ),
        .BANK1_PROFILE_EXEC_WIDTH  (BANK1_PROFILE_EXEC_WIDTH  ),
        .BANK1_DATA_POOL_MASK_WIDTH(BANK1_DATA_POOL_MASK_WIDTH),
        .NUM_REGION                (NUM_REGION                ),
        .PR_CTRL_STRIDE            (PR_CTRL_STRIDE            ),
        .DMA_INIT_TASK_CNT         (DMA_INIT_TASK_CNT         ),
        .DMA_EXEC_TASK_CNT         (DMA_EXEC_TASK_CNT         ),
        .PR_CTRL_TASK_CNT          (PR_CTRL_TASK_CNT          )
    ) dma_kernel_write (
        .clk   (clk   ),
        .nreset(nreset),

        // AXI Lite Write Address Channel
        .M_AXI_AWADDR (M_AXI_AWADDR ), ///// actually it is wire
        .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),

        // AXI Lite Write Data Channel
        .M_AXI_WDATA (M_AXI_WDATA ), ///// actually it is wire
        .M_AXI_WSTRB (M_AXI_WSTRB ),
        .M_AXI_WVALID(M_AXI_WVALID),
        .M_AXI_WREADY(M_AXI_WREADY),

        // AXI Lite Write Response Channel
        .M_AXI_BRESP (M_AXI_BRESP ),
        .M_AXI_BVALID(M_AXI_BVALID),
        .M_AXI_BREADY(M_AXI_BREADY),

        // bank 0 registers: batch size for the kernels, DMA and kernel control base addresses
        // 0x00 CTRL        : not used by this module, no connection
        // 0x01 MAIN_STATE  : not used by this module, no connection
        // 0x02 RECON_STATE : not used by this module, no connection
        // 0x03 EXEC_STATE  : not used by this module, no connection
        // 0x04 LAST_SESSION: not used by this module, no connection
        // 0x05 CUR_QUERY   : not used by this module, no connection
        // 0x06 AMT_QUERY   : not used by this module, no connection
        .b0_amt_query_per_iter_read_val(b0_amt_query_per_iter_read_val),
        .b0_dma_ip_addr                (b0_dma_ip_addr_read_val       ),
        .b0_pr_ip_addr                 (b0_pr_ip_addr_read_val        ),
        // 0x0A INTR_ENA    : not used by this module, no connection
        // 0x0B INTR_STATUS : not used by this module, no connection
        // 0x0C MPERF       : not used by this module, no connection
        // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: not used by this module, no connection

        // bank 1 fields of the current slot
        .b1_dma_src_addr_send_val     (b1_dma_src_addr_read_val     ), // actually it is a reg
        .b1_dma_src_size_send_val     (b1_dma_src_size_read_val     ), // actually it is a reg
        .b1_dma_des_addr_send_val     (b1_dma_des_addr_read_val     ),
        .b1_dma_des_size_send_val     (b1_dma_des_size_read_val     ),
        // 0x4 PROF_RECON   : not used by this module, no connection
        // 0x5 PROF_EXEC    : not used by this module, no connection
        // 0x6 RECON_SEL    : not used by this module, no connection
        .b1_vs_rm_exec_select_send_val(b1_vs_rm_exec_select_read_val),
        // 0x8 LOAD_MASK    : not used by this module, no connection
        // 0x9 STORE_MASK   : not used by this module, no connection
        // 0xA COMPLETE_MASK: not used by this module, no connection
        // 0xB NEXT         : not used by this module, no connection
        .dfx_exec_region_idx          (dfx_exec_region_idx          ),

        // slave input
        .dma_init_task(dma_init_task), ///// trigger slave dma to do somthing
        .dma_fin_task (dma_fin_task ),

        .pr_ctrl_task    (pr_ctrl_task    ),
        .pr_ctrl_fin_task(pr_ctrl_fin_task)

    );

/////////////////////////////////////////////////////////////
/////////// AXI LITE SlAVE  ////////////////////////////////
/////////////////////////////////////////////////////////////

DFX_Mng_Ps_Read #(
        .NUM_REGION                (NUM_REGION                ),
        .RM_COUNT                  (RM_COUNT                  ),
        .GLOB_ADDR_WIDTH           (GLOB_ADDR_WIDTH           ),
        .GLOB_DATA_WIDTH           (GLOB_DATA_WIDTH           ),
        .ADDR_BANK_LSB             (ADDR_BANK_LSB             ),
        .ADDR_BANK_WIDTH           (ADDR_BANK_WIDTH           ),
        .ADDR_ROW_LSB              (ADDR_ROW_LSB              ),
        .ADDR_ROW_WIDTH            (ADDR_ROW_WIDTH            ),
        .ADDR_COL_LSB              (ADDR_COL_LSB              ),
        .ADDR_COL_WIDTH            (ADDR_COL_WIDTH            ),
        .BANK0_CONTROL_WIDTH       (BANK0_CONTROL_WIDTH       ),
        .BANK0_STATE_BIT_LEN       (BANK0_STATE_BIT_LEN       ),
        .BANK0_QUERY_BIT_LEN       (BANK0_QUERY_BIT_LEN       ),
        .BANK1_INDEX_WIDTH         (BANK1_INDEX_WIDTH         ),
        .BANK1_DATA_ADDR_WIDTH     (BANK1_DATA_ADDR_WIDTH     ),
        .BANK1_DATA_SIZE_WIDTH     (BANK1_DATA_SIZE_WIDTH     ),
        .BANK1_RM_SELECT_WIDTH     (BANK1_RM_SELECT_WIDTH     ),
        .BANK1_PROFILE_RECON_WIDTH (BANK1_PROFILE_RECON_WIDTH ),
        .BANK1_PROFILE_EXEC_WIDTH  (BANK1_PROFILE_EXEC_WIDTH  ),
        .BANK1_DATA_POOL_MASK_WIDTH(BANK1_DATA_POOL_MASK_WIDTH)
    ) ps_read (

        .clk   (clk   ),
        .nreset(nreset),

        // Read Address Channel
        .S_AXI_ARADDR (S_AXI_ARADDR ),
        .S_AXI_ARVALID(S_AXI_ARVALID),
        .S_AXI_ARREADY(S_AXI_ARREADY),

        // Read Data Channel
        .S_AXI_RDATA (S_AXI_RDATA ), ////// read data output acctually it is a wire
        .S_AXI_RRESP (S_AXI_RRESP ),
        .S_AXI_RVALID(S_AXI_RVALID),
        .S_AXI_RREADY(S_AXI_RREADY),

        .b1_read_address_val(b1_read_address_val), //// the core takes the slot from bits ADDR_ROW_LSB and up
        .b1_read_indexer_req(b1_read_indexer_req), // actually it is a wire
        ////// bank1 interconnect

        .b1_dma_src_addr_send_val      (b1_dma_src_addr_read_val      ),
        .b1_dma_src_size_send_val      (b1_dma_src_size_read_val      ),
        .b1_dma_des_addr_send_val      (b1_dma_des_addr_read_val      ),
        .b1_dma_des_size_send_val      (b1_dma_des_size_read_val      ),
        .b1_prof_recon_send_val        (b1_prof_recon_read_val        ),
        .b1_prof_exec_send_val         (b1_prof_exec_read_val         ),
        .b1_vs_rm_recon_select_send_val(b1_vs_rm_recon_select_read_val),
        .b1_vs_rm_exec_select_send_val (b1_vs_rm_exec_select_read_val ),
        .b1_load_mask_send_val         (b1_load_mask_read_val         ),
        .b1_store_mask_send_val        (b1_store_mask_read_val        ),
        .b1_complete_mask_send_val     (b1_complete_mask_read_val     ),
        .b1_next_session_send_val      (b1_next_session_read_val      ),

        ////// bank0 interconnect
        // 0x00 CTRL: write only, no connection
        .b0_main_state_send_val        (b0_main_state_read_val        ),
        .b0_recon_state_send_val       (b0_recon_state_read_val       ),
        .b0_exec_state_send_val        (b0_exec_state_read_val        ),
        .b0_last_session_send_val      (b0_last_session_read_val      ),
        .b0_cur_query_send_val         (b0_cur_query_read_val         ),
        .b0_amt_query_send_val         (b0_amt_query_read_val         ),
        .b0_amt_query_per_iter_send_val(b0_amt_query_per_iter_read_val),
        .b0_dma_ip_addr_send_val       (b0_dma_ip_addr_read_val       ),
        .b0_pr_ip_addr_send_val        (b0_pr_ip_addr_read_val        ),
        .b0_intr_ena_send_val          (b0_intr_ena_read_val          ),
        .b0_intr_status_send_val       (b0_intr_status_read_val       ),
        .b0_mperf_send_val             (b0_mperf_read_val             )
        // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no connection

    );

DFX_Mng_Ps_Write #(
        .GLOB_ADDR_WIDTH           (GLOB_ADDR_WIDTH           ),
        .GLOB_DATA_WIDTH           (GLOB_DATA_WIDTH           ),
        .ADDR_BANK_LSB             (ADDR_BANK_LSB             ),
        .ADDR_BANK_WIDTH           (ADDR_BANK_WIDTH           ),
        .ADDR_ROW_LSB              (ADDR_ROW_LSB              ),
        .ADDR_ROW_WIDTH            (ADDR_ROW_WIDTH            ),
        .ADDR_COL_LSB              (ADDR_COL_LSB              ),
        .ADDR_COL_WIDTH            (ADDR_COL_WIDTH            ),
        .BANK0_CONTROL_WIDTH       (BANK0_CONTROL_WIDTH       ),
        .BANK0_STATE_BIT_LEN       (BANK0_STATE_BIT_LEN       ),
        .BANK0_QUERY_BIT_LEN       (BANK0_QUERY_BIT_LEN       ),
        .BANK1_INDEX_WIDTH         (BANK1_INDEX_WIDTH         ),
        .BANK1_DATA_ADDR_WIDTH     (BANK1_DATA_ADDR_WIDTH     ),
        .BANK1_DATA_SIZE_WIDTH     (BANK1_DATA_SIZE_WIDTH     ),
        .BANK1_RM_SELECT_WIDTH     (BANK1_RM_SELECT_WIDTH     ),
        .BANK1_PROFILE_RECON_WIDTH (BANK1_PROFILE_RECON_WIDTH ),
        .BANK1_PROFILE_EXEC_WIDTH  (BANK1_PROFILE_EXEC_WIDTH  ),
        .BANK1_DATA_POOL_MASK_WIDTH(BANK1_DATA_POOL_MASK_WIDTH)
    ) ps_write (
        .clk   (clk   ),
        .nreset(nreset),

        // AXI Lite Write Address Channel
        .S_AXI_AWADDR (S_AXI_AWADDR ),
        .S_AXI_AWVALID(S_AXI_AWVALID),
        .S_AXI_AWREADY(S_AXI_AWREADY),

        // AXI Lite Write Data Channel
        .S_AXI_WDATA (S_AXI_WDATA ),
        .S_AXI_WSTRB (S_AXI_WSTRB ),
        .S_AXI_WVALID(S_AXI_WVALID),
        .S_AXI_WREADY(S_AXI_WREADY),

        // AXI Lite Write Response Channel
        .S_AXI_BRESP (S_AXI_BRESP ),
        .S_AXI_BVALID(S_AXI_BVALID),
        .S_AXI_BREADY(S_AXI_BREADY),

        .b1_write_address_val(b1_write_address_val),

        //// bank0 interconnect
        .b0_control_cmd_send_val       (b0_control_cmd_write_val       ), .b0_control_cmd_send_req       (b0_control_cmd_write_req       ),
        // 0x01 MAIN_STATE : read only, no connection
        // 0x02 RECON_STATE: read only, no connection
        // 0x03 EXEC_STATE : read only, no connection
        .b0_last_session_send_val      (b0_last_session_write_val      ), .b0_last_session_send_req      (b0_last_session_write_req      ),
        // 0x05 CUR_QUERY  : read only, no connection
        .b0_amt_query_send_val         (b0_amt_query_write_val         ), .b0_amt_query_send_req         (b0_amt_query_write_req         ),
        .b0_amt_query_per_iter_send_val(b0_amt_query_per_iter_write_val), .b0_amt_query_per_iter_send_req(b0_amt_query_per_iter_write_req),
        .b0_dma_ip_addr_send_val       (b0_dma_ip_addr_write_val       ), .b0_dma_ip_addr_send_req       (b0_dma_ip_addr_write_req       ),
        .b0_pr_ip_addr_send_val        (b0_pr_ip_addr_write_val        ), .b0_pr_ip_addr_send_req        (b0_pr_ip_addr_write_req        ),
        .b0_intr_ena_send_val          (b0_intr_ena_write_val          ), .b0_intr_ena_send_req          (b0_intr_ena_write_req          ),
        // 0x0B INTR_STATUS: read only, no connection
        .b0_mperf_send_val             (b0_mperf_write_val             ), .b0_mperf_send_req             (b0_mperf_write_req             ),
        // 0x0D NUM_REGION, 0x10+r RM_COUNT[r]: constant from the RM_COUNT and NUM_REGION parameters, no connection

        //// bank1 interconnect

        .b1_dma_src_addr_send_val      (b1_dma_src_addr_write_val      ), .b1_dma_src_addr_send_req      (b1_dma_src_addr_write_req      ),
        .b1_dma_src_size_send_val      (b1_dma_src_size_write_val      ), .b1_dma_src_size_send_req      (b1_dma_src_size_write_req      ),
        .b1_dma_des_addr_send_val      (b1_dma_des_addr_write_val      ), .b1_dma_des_addr_send_req      (b1_dma_des_addr_write_req      ),
        .b1_dma_des_size_send_val      (b1_dma_des_size_write_val      ), .b1_dma_des_size_send_req      (b1_dma_des_size_write_req      ),
        .b1_prof_recon_send_val        (b1_prof_recon_write_val        ), .b1_prof_recon_send_req        (b1_prof_recon_write_req        ),
        .b1_prof_exec_send_val         (b1_prof_exec_write_val         ), .b1_prof_exec_send_req         (b1_prof_exec_write_req         ),
        .b1_vs_rm_recon_select_send_val(b1_vs_rm_recon_select_write_val), .b1_vs_rm_recon_select_send_req(b1_vs_rm_recon_select_write_req),
        .b1_vs_rm_exec_select_send_val (b1_vs_rm_exec_select_write_val ), .b1_vs_rm_exec_select_send_req (b1_vs_rm_exec_select_write_req ),
        .b1_load_mask_send_val         (b1_load_mask_write_val         ), .b1_load_mask_send_req         (b1_load_mask_write_req         ),
        .b1_store_mask_send_val        (b1_store_mask_write_val        ), .b1_store_mask_send_req        (b1_store_mask_write_req        ),
        .b1_complete_mask_send_val     (b1_complete_mask_write_val     ), .b1_complete_mask_send_req     (b1_complete_mask_write_req     ),
        .b1_next_session_send_val      (b1_next_session_write_val      ), .b1_next_session_send_req      (b1_next_session_write_req      )
    );


endmodule
