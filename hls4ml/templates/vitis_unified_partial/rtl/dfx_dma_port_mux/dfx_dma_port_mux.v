// SPDX-License-Identifier: Apache-2.0
// Connects the AXI DMA to the regions that use it: MM2S goes to the load port of the executing region,
// and the store port of the executing region goes to S2MM.
module Dfx_Dma_Port_Mux #
(
    parameter integer    DATA_WIDTH        = 32,
    parameter integer    NUM_REGION        = 2,
    parameter integer    NUM_LOAD_PORTS    = 1, /// at most MAX_LOAD_PORTS
    parameter integer    NUM_STORE_PORTS   = 1, /// at most MAX_STORE_PORTS
    // region of each port, 8 bits per port, up to 32 ports. Example: load ports for regions 0 and 3:
    //
    //   bit                 255 ... 16 | 15 ...... 8 | 7 ....... 0
    //   port                31 ...  2  | port 1      | port 0
    //   LOAD_PORT_REGION    0          | 8'd3        | 8'd0         = 0x0300
    //
    //   load port 1 sends data only while region 3 executes; the same rule holds for STORE_PORT_REGION
    parameter [8*32-1:0] LOAD_PORT_REGION  = 0,
    parameter [8*32-1:0] STORE_PORT_REGION = 0
)
(
    /////////////////////////////////////
    //// connect to DMA IP //////////////
    /////////////////////////////////////

    // from the DMA MM2S channel
    input  wire [DATA_WIDTH-1:0]   MM2S_TDATA,
    input  wire [DATA_WIDTH/8-1:0] MM2S_TKEEP,
    input  wire                    MM2S_TVALID,
    output wire                    MM2S_TREADY,
    input  wire                    MM2S_TLAST,

    // to the DMA S2MM channel
    output reg  [DATA_WIDTH-1:0]   S2MM_TDATA,
    output reg  [DATA_WIDTH/8-1:0] S2MM_TKEEP,
    output reg                     S2MM_TVALID,
    input  wire                    S2MM_TREADY,
    output reg                     S2MM_TLAST,

    input  wire [NUM_REGION-1:0]   exec_region,
    // hls-fpga-machine-learning insert decouple ports
    // one decouple input per port, for j < MAX_LOAD_PORTS and k < MAX_STORE_PORTS:
    //   input  wire                    decup_load_j,
    //   input  wire                    decup_store_k,

    // hls-fpga-machine-learning insert load ports
    // load data from dma to kernel
    // one AXI-Stream master per load port j, MM2S data to a region that reads the model input:
    //   output wire [DATA_WIDTH-1:0]   M_AXIS_j_TDATA,
    //   output wire [DATA_WIDTH/8-1:0] M_AXIS_j_TKEEP,
    //   output wire                    M_AXIS_j_TVALID,
    //   input  wire                    M_AXIS_j_TREADY,
    //   output wire                    M_AXIS_j_TLAST,

    // hls-fpga-machine-learning insert store ports
    // store data from kernel to dma
    // one AXI-Stream slave per store port k, from a region that writes the model output to S2MM:
    //   input  wire [DATA_WIDTH-1:0]   S_AXIS_k_TDATA,
    //   input  wire [DATA_WIDTH/8-1:0] S_AXIS_k_TKEEP,
    //   input  wire                    S_AXIS_k_TVALID,
    //   output wire                    S_AXIS_k_TREADY,
    //   input  wire                    S_AXIS_k_TLAST,

    input  wire                    clk
);

    // hls-fpga-machine-learning insert port counts
    // port counts of this build, the regions that use the DMA, for example:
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

    // ---- MM2S fan-out -------------------------------------------------------
    // hls-fpga-machine-learning insert load port outputs
    // four lines per load port j, every load port gets the MM2S data but only the active one gets TVALID:
    //   assign M_AXIS_j_TDATA  = MM2S_TDATA;
    //   assign M_AXIS_j_TKEEP  = MM2S_TKEEP;
    //   assign M_AXIS_j_TVALID = MM2S_TVALID & load_active[j];
    //   assign M_AXIS_j_TLAST  = MM2S_TLAST;

    // hls-fpga-machine-learning insert load port ready
    // MM2S TREADY from the active load port, one term per load port j, for example with 2 load ports:
    //   assign MM2S_TREADY = (load_active[0] & M_AXIS_0_TREADY) |
    //                        (load_active[1] & M_AXIS_1_TREADY);

    // ---- S2MM mux -----------------------------------------------------------
    wire [DATA_WIDTH-1:0]      s_tdata  [0:MAX_STORE_PORTS-1];
    wire [DATA_WIDTH/8-1:0]    s_tkeep  [0:MAX_STORE_PORTS-1];
    wire [MAX_STORE_PORTS-1:0] s_tvalid;
    wire [MAX_STORE_PORTS-1:0] s_tlast;
    // hls-fpga-machine-learning insert store port array
    // four lines per store port k, so the S2MM mux below can index the store ports:
    //   assign s_tdata [k] = S_AXIS_k_TDATA;
    //   assign s_tkeep [k] = S_AXIS_k_TKEEP;
    //   assign s_tvalid[k] = S_AXIS_k_TVALID;
    //   assign s_tlast [k] = S_AXIS_k_TLAST;

    integer sp;
    always @(*) begin
        S2MM_TDATA  = 0;
        S2MM_TKEEP  = 0;
        S2MM_TVALID = 0;
        S2MM_TLAST  = 0;
        for (sp = MAX_STORE_PORTS - 1; sp >= 0; sp = sp - 1) begin
            if (store_active[sp]) begin
                S2MM_TDATA  = s_tdata[sp];
                S2MM_TKEEP  = s_tkeep[sp];
                S2MM_TVALID = s_tvalid[sp];
                S2MM_TLAST  = s_tlast[sp];
            end
        end
    end
    // hls-fpga-machine-learning insert store port ready
    // one line per store port k, only the active store port sees the S2MM TREADY:
    //   assign S_AXIS_k_TREADY = S2MM_TREADY & store_active[k];

endmodule
