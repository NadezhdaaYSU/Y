# @error_bound on `fptaylor_extra_x_by_xy` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r32(in_x);  # parameter `x`, an F32
x1 = r32(in_y);  # parameter `y`, an F32
n2 = r32(x0 + x1);
m2 = x0 + x1;
n3 = r32(x0 / n2);
m3 = x0 / m2;
{ x0 in [1, 4] /\ x1 in [1, 4] ->
  |n3 - m3| <= 0.0000000956024 }
$ x1 in 32, x0 in 32;
