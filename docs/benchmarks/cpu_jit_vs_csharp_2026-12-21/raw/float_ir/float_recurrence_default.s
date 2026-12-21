float_recurrence:                       # @float_recurrence
# %bb.0:                                # %entry
	testq	%rdi, %rdi
	jle	.LBB2_7
# %bb.1:                                # %while.body.2.preheader
	movl	%edi, %eax
	andl	$7, %eax
	cmpq	$8, %rdi
	jb	.LBB2_5
# %bb.2:                                # %while.body.2.preheader.new
	vmovsd	.LCPI2_0(%rip), %xmm1           # xmm1 = [1.0000009999999999E+0,0.0E+0]
	vmovsd	.LCPI2_1(%rip), %xmm2           # xmm2 = [2.9999999999999999E-7,0.0E+0]
	vmovsd	.LCPI2_2(%rip), %xmm3           # xmm3 = [-1.9999E+0,0.0E+0]
	vmovsd	.LCPI2_3(%rip), %xmm4           # xmm4 = [2.0E+0,0.0E+0]
	movabsq	$9223372036854775800, %rcx      # imm = 0x7FFFFFFFFFFFFFF8
	andq	%rcx, %rdi
	.p2align	4
.LBB2_3:                                # %while.body.2
                                        # =>This Inner Loop Header: Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	addq	$-8, %rdi
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpltsd	%xmm0, %xmm4, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	jne	.LBB2_3
# %bb.4:                                # %while.end.3.loopexit.unr-lcssa
	testq	%rax, %rax
	je	.LBB2_7
.LBB2_5:                                # %while.body.2.epil.preheader
	vmovsd	.LCPI2_0(%rip), %xmm1           # xmm1 = [1.0000009999999999E+0,0.0E+0]
	vmovsd	.LCPI2_1(%rip), %xmm2           # xmm2 = [2.9999999999999999E-7,0.0E+0]
	vmovsd	.LCPI2_2(%rip), %xmm3           # xmm3 = [-1.9999E+0,0.0E+0]
	vmovsd	.LCPI2_3(%rip), %xmm4           # xmm4 = [2.0E+0,0.0E+0]
	.p2align	4
.LBB2_6:                                # %while.body.2.epil
                                        # =>This Inner Loop Header: Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	decq	%rax
	vaddsd	%xmm2, %xmm0, %xmm0
	vaddsd	%xmm3, %xmm0, %xmm5
	vcmpgtsd	%xmm4, %xmm0, %k1
	vmovsd	%xmm5, %xmm0, %xmm0 {%k1}
	jne	.LBB2_6
.LBB2_7:                                # %while.end.3
	retq
.Lfunc_end2:
