// SPDX-License-Identifier: Apache-2.0
// Based on the DFX4ML project by Tanawin, relicensed under Apache-2.0 for hls4ml.
module Dfx_Streamer #
(
    parameter integer    DATA_WIDTH         = 32,
    parameter integer    ITF_DATA_WIDTH     = 32,   // power of two, at least DATA_WIDTH
    parameter integer    AMT_ROW            = 4096,
    parameter integer    STATE_BIT_WIDTH    = 5,
    parameter integer    BANK1_ST_MSK_WIDTH = 8,
    parameter integer    BANK1_LD_MSK_WIDTH = 8,
    parameter integer    STREAMER_IDX       = 1, /// the index is start at one
    parameter integer    NUM_REGION         = 2,
    parameter integer    NUM_LOAD_PORTS     = 1, /// the first NUM_LOAD_PORTS load ports are used, at most MAX_LOAD_PORTS
    parameter integer    NUM_STORE_PORTS    = 1, /// the first NUM_STORE_PORTS store ports are used, at most MAX_STORE_PORTS
    // region of each port, 8 bits per port, up to 32 ports. Example: load ports for regions 0 and 3:
    //
    //   bit                 255 ... 16 | 15 ...... 8 | 7 ....... 0
    //   port                31 ...  2  | port 1      | port 0
    //   LOAD_PORT_REGION    0          | 8'd3        | 8'd0         = 0x0300
    //
    //   load port 1 sends data only while region 3 executes; the same rule holds for STORE_PORT_REGION
    parameter [8*32-1:0] LOAD_PORT_REGION   = 0,
    parameter [8*32-1:0] STORE_PORT_REGION  = 0,
    parameter            RAM_STYLE          = "ultra", // "ultra" or "block"
    parameter integer    BANK_DEPTH         = 4096
)
(
    input wire                        clk,
    input wire                        nreset,


    // hls-fpga-machine-learning insert decouple ports
    // one decouple input per port, for j < MAX_LOAD_PORTS and k < MAX_STORE_PORTS:
    //   input  wire                        decup_load_j,
    //   input  wire                        decup_store_k,

    // hls-fpga-machine-learning insert store ports (store data from kernel)
    // one AXI-Stream slave per store port k, from a region that writes this streamer:
    //   input  wire [ITF_DATA_WIDTH-1:0]   S_AXI_k_TDATA,
    //   input  wire                        S_AXI_k_TVALID,
    //   output wire                        S_AXI_k_TREADY,
    //   input  wire                        S_AXI_k_TLAST,

    // hls-fpga-machine-learning insert load ports (load data to kernel )
    // one AXI-Stream master per load port j, to a region that reads this streamer:
    //   output wire [ITF_DATA_WIDTH-1:0]   M_AXI_j_TDATA,
    //   output wire [ITF_DATA_WIDTH/8-1:0] M_AXI_j_TKEEP,
    //   output wire                        M_AXI_j_TVALID,
    //   input  wire                        M_AXI_j_TREADY,
    //   output wire                        M_AXI_j_TLAST,

    // control signal

    // region that executes now, one-hot; a port is used only while its region executes and is not decoupled
    input wire [NUM_REGION-1:0]         exec_region,
    input wire[BANK1_ST_MSK_WIDTH-1: 0] storeReset_pool,
    input wire[BANK1_LD_MSK_WIDTH-1: 0] loadReset_pool ,
    input wire[BANK1_ST_MSK_WIDTH-1: 0] storeInit_pool ,
    input wire[BANK1_LD_MSK_WIDTH-1: 0] loadInit_pool  ,

    // store complete connect it to mgsFinExec
    output wire finStore,

    // out put wire for debugging
    output wire [STATE_BIT_WIDTH-1:0]   dbg_state          ,
    output wire [$clog2(AMT_ROW)-1+1:0] dbg_amt_store_bytes,
    output wire [$clog2(AMT_ROW)-1+1:0] dbg_amt_load_bytes

);

    // ---- port select --------------------------------------------------------
    // hls-fpga-machine-learning insert port counts
    // port counts of this build, the largest of all streamers, for example:
    //   localparam MAX_LOAD_PORTS  = 2;
    //   localparam MAX_STORE_PORTS = 1;
    wire [MAX_LOAD_PORTS-1:0]  load_active;
    wire [MAX_STORE_PORTS-1:0] store_active;
    // hls-fpga-machine-learning insert decouple vectors
    // the decouple inputs packed into one vector per side, port 0 in bit 0, for example with 2 load ports:
    //   wire [MAX_LOAD_PORTS-1:0]  decup_load  = {decup_load_1, decup_load_0};
    //   wire [MAX_STORE_PORTS-1:0] decup_store = {decup_store_0};
    genvar p;
    generate
        for (p = 0; p < MAX_LOAD_PORTS; p = p + 1) begin : LOAD_SEL
            assign load_active[p]  = (p < NUM_LOAD_PORTS)  & ~decup_load[p]  & exec_region[LOAD_PORT_REGION[8*p +: 8]];
        end
        for (p = 0; p < MAX_STORE_PORTS; p = p + 1) begin : STORE_SEL
            assign store_active[p] = (p < NUM_STORE_PORTS) & ~decup_store[p] & exec_region[STORE_PORT_REGION[8*p +: 8]];
        end
    endgenerate



    ////////////////////////////////////////////////////////////////////////////////
    // ---- *_CLEAN signals: one internal stream per side, between the ports and the FSM ----
    //
    //   store ports (from the kernel)                                              load ports (to the kernel)
    //
    //   S_AXI_0 --+                                                                  +--> M_AXI_0
    //   S_AXI_1 --+--> S_AXI_*_CLEAN --> [ FSM + memory banks ] --> M_AXI_*_CLEAN ---+--> M_AXI_1
    //   S_AXI_k --+                                                                  +--> M_AXI_j
    //             mux: only the active    STORE writes rows        fan-out: TDATA and TLAST to every
    //             store port passes       LOAD reads rows          load port, TVALID to the active one
    //
    //   inside [ FSM + memory banks ]: see the pipeline registers below (s_pip_*, bank_rdata, m_pip_data)
    //
    //   ready goes back the other way:
    //   S_AXI_k_TREADY     = S_AXI_TREADY_CLEAN & store_active[k]            // S_AXI_TREADY_CLEAN: the FSM is in STORE
    //   M_AXI_TREADY_CLEAN = OR over j of (load_active[j] & M_AXI_j_TREADY)  // the FSM moves to the next row
    //
    //   store_active and load_active: the port's region executes and the port is not decoupled (port select above)

    // ---- store side: the active store port drives the internal slave signals ----
    ////////////////////////////////////////////////////////////////////////////////
    wire [ITF_DATA_WIDTH-1:0]  s_tdata  [0:MAX_STORE_PORTS-1];
    wire [MAX_STORE_PORTS-1:0] s_tvalid;
    wire [MAX_STORE_PORTS-1:0] s_tlast;
    // hls-fpga-machine-learning insert store port array
    // three lines per store port k, so the mux below can index the store ports:
    //   assign s_tdata [k] = S_AXI_k_TDATA;
    //   assign s_tvalid[k] = S_AXI_k_TVALID;
    //   assign s_tlast [k] = S_AXI_k_TLAST;

    reg [ITF_DATA_WIDTH-1:0] S_AXI_TDATA_CLEAN;
    reg                      S_AXI_TVALID_CLEAN;
    reg                      S_AXI_TLAST_CLEAN;
    integer sp;
    always @(*) begin
        S_AXI_TDATA_CLEAN  = 0;
        S_AXI_TVALID_CLEAN = 0;
        S_AXI_TLAST_CLEAN  = 0;
        for (sp = MAX_STORE_PORTS - 1; sp >= 0; sp = sp - 1) begin
            if (store_active[sp]) begin
                S_AXI_TDATA_CLEAN  = s_tdata[sp];
                S_AXI_TVALID_CLEAN = s_tvalid[sp];
                S_AXI_TLAST_CLEAN  = s_tlast[sp];
            end
        end
    end
    wire S_AXI_TREADY_CLEAN;
    // hls-fpga-machine-learning insert store port ready
    // one line per store port k, only the active store port sees TREADY:
    //   assign S_AXI_k_TREADY = S_AXI_TREADY_CLEAN & store_active[k];

    /////////////////////////////////////////////////////////////////////////////
    // ---- load side: the FSM output goes to the active load ports -------------
    /////////////////////////////////////////////////////////////////////////////
    reg [ITF_DATA_WIDTH-1:0]  M_AXI_TDATA_CLEAN;
    reg                       M_AXI_TVALID_CLEAN;
    reg                       M_AXI_TLAST_CLEAN;
    // hls-fpga-machine-learning insert load port ready
    // TREADY of the active load port, one term per load port j, for example with 2 load ports:
    //   wire M_AXI_TREADY_CLEAN = (load_active[0] & M_AXI_0_TREADY) |
    //                             (load_active[1] & M_AXI_1_TREADY);

    // hls-fpga-machine-learning insert load port outputs
    // four lines per load port j, every load port gets the data but only the active one gets TVALID:
    //   assign M_AXI_j_TDATA  = M_AXI_TDATA_CLEAN;
    //   assign M_AXI_j_TVALID = M_AXI_TVALID_CLEAN & load_active[j];
    //   assign M_AXI_j_TLAST  = M_AXI_TLAST_CLEAN;
    //   assign M_AXI_j_TKEEP  = {(ITF_DATA_WIDTH/8){1'b1}};

    //// we accept all dfx controller command to make it easier to compute
    wire storeReset = storeReset_pool[STREAMER_IDX];
    wire loadReset  = loadReset_pool [STREAMER_IDX];
    wire storeInit  = storeInit_pool [STREAMER_IDX];
    wire loadInit   = loadInit_pool  [STREAMER_IDX];



///// declare state

localparam STATUS_IDLE       = 5'b00000;
localparam STATUS_STORE      = 5'b00001; // start store to the pipeline
localparam STATUS_FIN_STORE  = 5'b00010; // latency 1 state to make the pipeline finish
localparam STATUS_PRE_LOAD   = 5'b00100; // latency 1 state to make the load data
localparam STATUS_LOAD       = 5'b01000; // loading the data
localparam STATUS_AFT_LOAD   = 5'b10000; // cleanup the load interface


localparam STORAGE_IDX_WIDTH = $clog2(AMT_ROW);
localparam TRACKER_IDX_WIDTH = STORAGE_IDX_WIDTH + 1;

///// memory banking: one bank is BANK_DEPTH rows, the native depth of the RAM (URAM 4096, BRAM 512)
localparam BANK_ROW_LOG2     = $clog2(BANK_DEPTH);
localparam ROWS_PER_BANK     = BANK_DEPTH;
localparam NUM_BANKS         = (AMT_ROW + ROWS_PER_BANK - 1) / ROWS_PER_BANK;
localparam BANK_SEL_WIDTH    = (NUM_BANKS <= 1) ? 1 : $clog2(NUM_BANKS);

reg[STATE_BIT_WIDTH  -1: 0] state;
reg[TRACKER_IDX_WIDTH-1: 0] amt_store_bytes;
reg[TRACKER_IDX_WIDTH-1: 0] amt_load_bytes;
reg storeIntr;

/////////////////////////////////////
////// pipeline IO //////////////////
/////////////////////////////////////

//   inside [ FSM + memory banks ]: one register stage on the write and on the read
//
//   write: S_AXI_TDATA_CLEAN --> s_pip_data, s_pip_valid --> mem[row] of bank (row >> BANK_ROW_LOG2)
//          (in STORE, on TVALID)  registered                  row = amt_store_bytes - 1
//   read:  rd_addr                  --> mem[rd_addr] of bank (rd_addr >> BANK_ROW_LOG2) --> bank_rdata[b]  // registered
//          rd_addr >> BANK_ROW_LOG2 --> bank_sel_q                                                         // registered with the read
//          m_pip_data = bank_rdata[bank_sel_q] --> M_AXI_TDATA_CLEAN in LOAD, zero-padded to ITF_DATA_WIDTH

reg                  s_pip_valid;
reg [DATA_WIDTH-1:0] s_pip_data;

// bank_rdata: plain reg array, so dynamic indexing is legal here (unlike generate hierarchy)
reg [DATA_WIDTH-1:0]     bank_rdata [0:NUM_BANKS-1];
reg [BANK_SEL_WIDTH-1:0] bank_sel_q;

// m_pip_data is a 1-cycle-delayed read output, muxed from the correct bank
wire [DATA_WIDTH-1:0] m_pip_data = bank_rdata[bank_sel_q];

/////////////////////////////////////
////// axi signal assign ////////////
/////////////////////////////////////

///////// store
assign S_AXI_TREADY_CLEAN = (state == STATUS_STORE) && S_AXI_TVALID_CLEAN;
///////// interrupt signal
assign finStore = storeIntr;
/////////// debug signal
assign dbg_state           = state;
assign dbg_amt_store_bytes = amt_store_bytes;
assign dbg_amt_load_bytes  = amt_load_bytes;

/////////////////////////////////////
///// Memory: generate one bank per ROWS_PER_BANK rows
///// Write and read entirely inside generate so only static indices are used.
///// bank_rdata (plain reg array) is used for the output mux outside.
/////////////////////////////////////

// Read address and enable (combinatorial from registered control signals)
wire rd_preload = (state == STATUS_PRE_LOAD); // load on preload
wire rd_load_en = (state == STATUS_LOAD) &&   // load to contiue
                  ((M_AXI_TVALID_CLEAN && M_AXI_TREADY_CLEAN) | (amt_load_bytes == 0)) && // same rule as STATUS_LOAD: read one row ahead
                  ((amt_load_bytes + 1) < amt_store_bytes);
wire                       rd_en   = rd_preload | rd_load_en;
wire [TRACKER_IDX_WIDTH:0] rd_addr = rd_preload ? 0 : (amt_load_bytes + 1);

genvar b;
generate
    for (b = 0; b < NUM_BANKS; b = b + 1) begin : MEM_BANK
        wire wr_en = s_pip_valid && ((amt_store_bytes - 1) >> BANK_ROW_LOG2 == b);
        wire rd_hit = rd_en && (rd_addr >> BANK_ROW_LOG2 == b);
        if (RAM_STYLE == "ultra") begin : URAM
            (* ram_style = "ultra" *) reg [DATA_WIDTH-1:0] mem [0:ROWS_PER_BANK-1];
            always @(posedge clk) begin
                if (wr_en)  mem[(amt_store_bytes - 1) & (ROWS_PER_BANK - 1)] <= s_pip_data;
                if (rd_hit) bank_rdata[b] <= mem[rd_addr & (ROWS_PER_BANK - 1)];
            end
        end else begin : BRAM
            (* ram_style = "block" *) reg [DATA_WIDTH-1:0] mem [0:ROWS_PER_BANK-1];
            always @(posedge clk) begin
                if (wr_en)  mem[(amt_store_bytes - 1) & (ROWS_PER_BANK - 1)] <= s_pip_data;
                if (rd_hit) bank_rdata[b] <= mem[rd_addr & (ROWS_PER_BANK - 1)];
            end
        end
    end
endgenerate

// Register bank select so it aligns with bank_rdata latency
always @(posedge clk) begin
    if (rd_en)
        bank_sel_q <= rd_addr >> BANK_ROW_LOG2;
end

/////////////////////////////////////
////// control system    ////////////
/////////////////////////////////////
always @(posedge clk) begin

    if (~nreset) begin
        state              <= STATUS_IDLE;
        amt_store_bytes    <= 0;
        amt_load_bytes     <= -1;
        storeIntr          <= 0;
        M_AXI_TVALID_CLEAN <= 0;
        s_pip_valid        <= 0;
    end else begin
        case (state)
            STATUS_IDLE    : begin
                    if (storeReset) begin
                        amt_store_bytes <= 0;
                    end else if (loadReset) begin
                        amt_load_bytes <= -1;
                    end else if (storeInit) begin
                        state <= STATUS_STORE;
                    end else if (loadInit & (amt_store_bytes > 0)) begin
                        state <= STATUS_PRE_LOAD;
                    end
                    M_AXI_TVALID_CLEAN <= 0;
                    s_pip_valid        <= 0;
                    storeIntr          <= 0;
            end
            //////////// case store data to the internal memory
            STATUS_STORE    : begin
                s_pip_valid <= 0;
                if (S_AXI_TVALID_CLEAN)begin
                    amt_store_bytes <= amt_store_bytes + 1;
                    s_pip_valid     <= 1;
                    s_pip_data      <= S_AXI_TDATA_CLEAN[DATA_WIDTH-1:0];
                    if (S_AXI_TLAST_CLEAN)begin
                        state     <= STATUS_FIN_STORE;
                    end
                end
            end

            STATUS_FIN_STORE : begin
                s_pip_valid <= 0;
                storeIntr   <= 1;
                state       <= STATUS_IDLE;
            end

            STATUS_PRE_LOAD : begin
                state <= STATUS_LOAD;
                amt_load_bytes <= amt_load_bytes + 1;
            end

            STATUS_LOAD    : begin

                // send the next row on a handshake. amt_load_bytes == 0 is the first LOAD cycle (PRE_LOAD moved it from -1 to 0):
                // TVALID is still 0 there, so no handshake can happen and the first row must go out without one
                if ( (M_AXI_TVALID_CLEAN && M_AXI_TREADY_CLEAN) | (amt_load_bytes == 0)) begin

                    M_AXI_TVALID_CLEAN <= 1;
                    M_AXI_TDATA_CLEAN  <= (ITF_DATA_WIDTH > DATA_WIDTH) ?
                                              {{(ITF_DATA_WIDTH-DATA_WIDTH){1'b0}}, m_pip_data} :
                                              m_pip_data;
                    M_AXI_TLAST_CLEAN  <= (amt_load_bytes == (amt_store_bytes-1));
                    amt_load_bytes <= amt_load_bytes + 1;
                    if (amt_load_bytes == (amt_store_bytes-1))begin
                        state <= STATUS_AFT_LOAD;
                    end
                end
            end

            STATUS_AFT_LOAD    : begin
                if (M_AXI_TVALID_CLEAN && M_AXI_TREADY_CLEAN)begin
                    M_AXI_TVALID_CLEAN <= 0;
                    M_AXI_TLAST_CLEAN  <= 0;
                    state <= STATUS_IDLE;
                end
            end

            default: begin end

        endcase
    end

end


endmodule
