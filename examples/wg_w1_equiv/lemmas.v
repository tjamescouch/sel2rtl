module lem_pop7 (input wire [6:0] x, output wire ok);
  wire c0, c1, c2;
  MIRROR1F_POP7_3_GDS u (.X0(x[0]), .X1(x[1]), .X2(x[2]), .X3(x[3]), .X4(x[4]), .X5(x[5]), .X6(x[6]), .C0(c0), .C1(c1), .C2(c2));
  assign ok = ({1'b0, c2, c1, c0} == ({3'b0,x[0]}+{3'b0,x[1]}+{3'b0,x[2]}+{3'b0,x[3]}+{3'b0,x[4]}+{3'b0,x[5]}+{3'b0,x[6]}));
endmodule
module lem_fa (input wire a, input wire b, input wire ci, output wire ok);
  wire sn, con;
  FA24_1F_CUST u (.A(a), .B(b), .CI(ci), .SN(sn), .CON(con));
  assign ok = (({2'b0, ~sn} + {1'b0, ~con, 1'b0}) == ({2'b0,a}+{2'b0,b}+{2'b0,ci}));
endmodule
module lem_tail (input wire [9:0] s, output wire ok);
  wire signed [9:0] sum_0 = s;
  wire signed [9:0] sh_0 = sum_0 >>> 3;
  wire [2:0] relu_0 = sh_0[9] ? 3'd0 : ((|sh_0[8:3]) ? 3'd7 : sh_0[2:0]);
  reg [3:0] r2_0; always @(*) case (relu_0) 3'd0: r2_0=4'd0; 3'd1: r2_0=4'd0; 3'd2: r2_0=4'd1; 3'd3: r2_0=4'd2; 3'd4: r2_0=4'd4; 3'd5: r2_0=4'd6; 3'd6: r2_0=4'd9; default: r2_0=4'd12; endcase
  wire signed [11:0] s0 = $signed(s);
  wire signed [11:0] h0 = s0 >>> 3;
  wire [2:0] c0 = (h0 < 0) ? 3'd0 : (h0 > 7) ? 3'd7 : h0[2:0];
  wire [3:0] y = (c0==3'd2) ? 4'd1 : (c0==3'd3) ? 4'd2 : (c0==3'd4) ? 4'd4 : (c0==3'd5) ? 4'd6 : (c0==3'd6) ? 4'd9 : (c0==3'd7) ? 4'd12 : 4'd0;
  assign ok = (r2_0 == y);
endmodule
