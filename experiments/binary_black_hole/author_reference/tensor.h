#pragma once
#define NDIM 4
enum {TT, XX, YY, ZZ};
enum {X1,Y1,Z1,X2,Y2,Z2,VX1,VY1,VZ1,VX2,VY2,VZ2,AX1,AY1,AZ1,AX2,AY2,AZ2,M1T,M2T};
#define DECLARE_CCTK_PARAMETERS const double AST_adjust_mass1=1, AST_adjust_mass2=1, AST_a1_buffer=0, AST_a2_buffer=0, AST_cutoff_floor=0
