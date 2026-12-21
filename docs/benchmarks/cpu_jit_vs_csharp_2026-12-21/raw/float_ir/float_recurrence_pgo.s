float_recurrence:                       # @float_recurrence
# %bb.0:                                # %entry
	testq	%rdi, %rdi
	jle	.LBB2_25
# %bb.1:                                # %while.body.2.preheader
	movl	%edi, %eax
	andl	$7, %eax
	cmpq	$8, %rdi
	jb	.LBB2_21
# %bb.2:                                # %while.body.2.preheader.new
	vmovsd	.LCPI2_0(%rip), %xmm1           # xmm1 = [1.0000009999999999E+0,0.0E+0]
	vmovsd	.LCPI2_1(%rip), %xmm2           # xmm2 = [2.9999999999999999E-7,0.0E+0]
	vmovsd	.LCPI2_2(%rip), %xmm3           # xmm3 = [2.0E+0,0.0E+0]
	vmovsd	.LCPI2_3(%rip), %xmm4           # xmm4 = [-1.9999E+0,0.0E+0]
	movabsq	$9223372036854775800, %rcx      # imm = 0x7FFFFFFFFFFFFFF8
	andq	%rcx, %rdi
	.p2align	4
.LBB2_3:                                # %while.body.2
                                        # =>This Inner Loop Header: Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_4
# %bb.5:                                # %merge.6
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_6
.LBB2_7:                                # %merge.6.1
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_8
.LBB2_9:                                # %merge.6.2
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_10
.LBB2_11:                               # %merge.6.3
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_12
.LBB2_13:                               # %merge.6.4
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_14
.LBB2_15:                               # %merge.6.5
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_16
.LBB2_17:                               # %merge.6.6
                                        #   in Loop: Header=BB2_3 Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_18
.LBB2_19:                               # %merge.6.7
                                        #   in Loop: Header=BB2_3 Depth=1
	addq	$-8, %rdi
	jne	.LBB2_3
	jmp	.LBB2_20
.LBB2_4:                                # %then.4
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_7
.LBB2_6:                                # %then.4.1
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_9
.LBB2_8:                                # %then.4.2
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_11
.LBB2_10:                               # %then.4.3
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_13
.LBB2_12:                               # %then.4.4
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_15
.LBB2_14:                               # %then.4.5
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_17
.LBB2_16:                               # %then.4.6
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	jbe	.LBB2_19
.LBB2_18:                               # %then.4.7
                                        #   in Loop: Header=BB2_3 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	addq	$-8, %rdi
	jne	.LBB2_3
.LBB2_20:                               # %while.end.3.loopexit.unr-lcssa
	testq	%rax, %rax
	je	.LBB2_25
.LBB2_21:                               # %while.body.2.epil.preheader
	vmovsd	.LCPI2_0(%rip), %xmm1           # xmm1 = [1.0000009999999999E+0,0.0E+0]
	vmovsd	.LCPI2_1(%rip), %xmm2           # xmm2 = [2.9999999999999999E-7,0.0E+0]
	vmovsd	.LCPI2_2(%rip), %xmm3           # xmm3 = [2.0E+0,0.0E+0]
	vmovsd	.LCPI2_3(%rip), %xmm4           # xmm4 = [-1.9999E+0,0.0E+0]
	.p2align	4
.LBB2_22:                               # %while.body.2.epil
                                        # =>This Inner Loop Header: Depth=1
	vmulsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm2, %xmm0, %xmm0
	vucomisd	%xmm3, %xmm0
	ja	.LBB2_23
# %bb.24:                               # %merge.6.epil
                                        #   in Loop: Header=BB2_22 Depth=1
	decq	%rax
	jne	.LBB2_22
	jmp	.LBB2_25
.LBB2_23:                               # %then.4.epil
                                        #   in Loop: Header=BB2_22 Depth=1
	vaddsd	%xmm4, %xmm0, %xmm0
	decq	%rax
	jne	.LBB2_22
.LBB2_25:                               # %while.end.3
	retq
.Lfunc_end2:
