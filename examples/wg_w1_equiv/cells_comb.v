// Combinational evaluation models (transparent registers, for combinational proof/eval only)
// matching the custom cell definitions in mjtomei/compression fc_signoff/cells/v5_custom_cells_behav.v
// by Matthew Tomei (@mjtomei).
module FA24_1F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  assign SN  = ~(A ^ B ^ CI);
  assign CON = ~((A & B) | (B & CI) | (A & CI));
endmodule
module MIRROR1F_POP7_3_GDS (
  input wire X0, input wire X1, input wire X2, input wire X3, input wire X4, input wire X5, input wire X6,
  output wire C0, output wire C1, output wire C2
);
  wire [2:0] cnt = {2'b0, X0} + {2'b0, X1} + {2'b0, X2} + {2'b0, X3} +
                   {2'b0, X4} + {2'b0, X5} + {2'b0, X6};
  assign {C2, C1, C0} = cnt;
endmodule
module BUFx8_ASAP7_75t_SL (input wire A, output wire Y); assign Y = A; endmodule
module BUFx4_ASAP7_75t_SL (input wire A, output wire Y); assign Y = A; endmodule
module INVx8_ASAP7_75t_SL (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx1_ASAP7_75t_SL (input wire A, output wire Y); assign Y = ~A; endmodule
// registers made transparent, for the combinational proof only
module TCFF_1F_QUAD_CUST (input wire CLK, input wire D0, input wire D1, input wire D2, input wire D3, output wire Q0, output wire Q1, output wire Q2, output wire Q3);
  assign Q0=D0; assign Q1=D1; assign Q2=D2; assign Q3=D3;
endmodule
