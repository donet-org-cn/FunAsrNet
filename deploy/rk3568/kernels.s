// GNU as, Linux AArch64. Each output row has one scale per 32 signed bytes.
// x0: 4-way interleaved weights, x1: scales, x2: input, x3: input scales
// x4: output, w5: K/32, w6: number of output quartets, w7: output stride in bytes.
// Only the integer sums may be reassociated. FP32 scaling and FMLA follow K order.
.arch armv8.2-a+dotprod+fp16
.text

.p2align 6
.global fun_q8_one
.type fun_q8_one, %function
fun_q8_one:
    movi v31.4s, 0
1:
    mov x9, x2
    mov x10, x3
    mov w11, w5
    movi v30.4s, 0
2:
    ldp q0, q1, [x0]
    ldp q16, q17, [x9], #32
    movi v18.4s, 0
    ldp q2, q3, [x0, #32]
    movi v19.4s, 0
    prfm pldl1keep, [x0, #512]
    prfm pldl1keep, [x0, #(512+64)]
    ldp q4, q5, [x0, #64]
    sdot v18.4s, v0.16b, v16.4b[0]
    sdot v19.4s, v1.16b, v16.4b[1]
    ldp q6, q7, [x0, #96]
    sdot v18.4s, v2.16b, v16.4b[2]
    sdot v19.4s, v3.16b, v16.4b[3]
    ldr q20, [x1], #16
    add x0, x0, #128
    ldr s21, [x10], #4
    sdot v18.4s, v4.16b, v17.4b[0]
    sdot v19.4s, v5.16b, v17.4b[1]
    subs w11, w11, #1
    fmul v20.4s, v20.4s, v21.s[0]
    sdot v18.4s, v6.16b, v17.4b[2]
    sdot v19.4s, v7.16b, v17.4b[3]
    add v18.4s, v18.4s, v19.4s
    scvtf v18.4s, v18.4s
    fmla v30.4s, v18.4s, v20.4s
    b.ne 2b
    subs w6, w6, #1
    fadd v30.4s, v30.4s, v31.4s
    str q30, [x4], #16
    b.ne 1b
    ret
.size fun_q8_one, .-fun_q8_one

// Four consecutive input frames are packed as [block, frame, 32].
// w7 is used only on output. d8-d15 are callee-saved, so use v0-v7 and v16-v31.
.macro dot4 a, b, c, d, w, lane
    sdot v24.4s, \w\().16b, \a\().4b[\lane]
    sdot v25.4s, \w\().16b, \b\().4b[\lane]
    sdot v26.4s, \w\().16b, \c\().4b[\lane]
    sdot v27.4s, \w\().16b, \d\().4b[\lane]
.endm
.p2align 6
.global fun_q8_four
.type fun_q8_four, %function
fun_q8_four:
    // The upper half of w6 is the number of valid frames in this tile.
    lsr w15, w6, #16
    uxth w6, w6
    add x12, x4, w7, uxtw
    add x13, x12, w7, uxtw
    add x14, x13, w7, uxtw
1:
    mov x9, x2
    mov x10, x3
    mov w11, w5
    movi v28.4s, 0
    movi v29.4s, 0
    movi v30.4s, 0
    movi v31.4s, 0
2:
    ldp q0, q1, [x9]
    movi v24.4s, 0
    ldp q2, q3, [x9, #32]
    movi v25.4s, 0
    ldp q4, q5, [x9, #64]
    movi v26.4s, 0
    ldp q6, q7, [x9, #96]
    movi v27.4s, 0
    ldp q16, q17, [x0]
    add x9, x9, #128
    ldp q18, q19, [x0, #32]
    prfm pldl1keep, [x0, #512]
    prfm pldl1keep, [x0, #576]
    dot4 v0,v2,v4,v6,v16,0
    ldp q20, q21, [x0, #64]
    dot4 v0,v2,v4,v6,v17,1
    ldp q22, q23, [x0, #96]
    dot4 v0,v2,v4,v6,v18,2
    add x0, x0, #128
    dot4 v0,v2,v4,v6,v19,3
    ldr q16, [x1], #16
    dot4 v1,v3,v5,v7,v20,0
    ldr q17, [x10], #16
    dot4 v1,v3,v5,v7,v21,1
    fmul v0.4s, v16.4s, v17.s[0]
    fmul v2.4s, v16.4s, v17.s[1]
    dot4 v1,v3,v5,v7,v22,2
    fmul v4.4s, v16.4s, v17.s[2]
    fmul v6.4s, v16.4s, v17.s[3]
    dot4 v1,v3,v5,v7,v23,3
    subs w11, w11, #1
    scvtf v24.4s, v24.4s
    scvtf v25.4s, v25.4s
    scvtf v26.4s, v26.4s
    scvtf v27.4s, v27.4s
    fmla v28.4s, v24.4s, v0.4s
    fmla v29.4s, v25.4s, v2.4s
    fmla v30.4s, v26.4s, v4.4s
    fmla v31.4s, v27.4s, v6.4s
    b.ne 2b
    movi v0.4s, 0
    subs w6, w6, #1
    fadd v28.4s, v28.4s, v0.4s
    fadd v29.4s, v29.4s, v0.4s
    fadd v30.4s, v30.4s, v0.4s
    fadd v31.4s, v31.4s, v0.4s
    str q28, [x4], #16
    str q29, [x12], #16
    tbz w15, #2, 3f
    str q30, [x13], #16
    str q31, [x14], #16
    b.ne 1b
    ret
3:
    tbz w15, #0, 4f
    str q30, [x13], #16
4:
    b.ne 1b
    ret
.size fun_q8_four, .-fun_q8_four


// Two successive four-frame tiles. Reuse each signed weight across eight frames.
// x8/x9: activations; x10/x11: scales. Preserve the low halves of v8..v15.
.macro dot8 w, lane
    sdot v16.4s, \w\().16b, v0.4b[\lane]
    sdot v17.4s, \w\().16b, v1.4b[\lane]
    sdot v18.4s, \w\().16b, v2.4b[\lane]
    sdot v19.4s, \w\().16b, v3.4b[\lane]
    sdot v20.4s, \w\().16b, v4.4b[\lane]
    sdot v21.4s, \w\().16b, v5.4b[\lane]
    sdot v22.4s, \w\().16b, v6.4b[\lane]
    sdot v23.4s, \w\().16b, v7.4b[\lane]
.endm
.p2align 6
.global fun_q8_eight
.type fun_q8_eight, %function
fun_q8_eight:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    lsr w15, w6, #16
    uxth w6, w6
    uxtw x5, w5
    add x13, x2, x5, lsl #7
    add x14, x3, x5, lsl #4
    uxtw x7, w7
1:
    mov x8, x2
    mov x9, x13
    mov x10, x3
    mov x11, x14
    mov w12, w5
    movi v24.4s, 0
    movi v25.4s, 0
    movi v26.4s, 0
    movi v27.4s, 0
    movi v28.4s, 0
    movi v29.4s, 0
    movi v30.4s, 0
    movi v31.4s, 0
2:
    ldp q8, q9, [x0]
    movi v16.4s, 0
    ldr q0, [x8]
    movi v17.4s, 0
    ldr q1, [x8, #32]
    movi v18.4s, 0
    ldr q2, [x8, #64]
    movi v19.4s, 0
    ldr q3, [x8, #96]
    movi v20.4s, 0
    ldr q4, [x9]
    movi v21.4s, 0
    ldr q5, [x9, #32]
    movi v22.4s, 0
    ldr q6, [x9, #64]
    movi v23.4s, 0
    ldr q7, [x9, #96]
    ldp q10, q11, [x0, #32]
    prfm pldl1keep, [x0, #512]
    dot8 v8,0
    ldp q12, q13, [x0, #64]
    prfm pldl1keep, [x0, #576]
    dot8 v9,1
    ldp q14, q15, [x0, #96]
    add x0, x0, #128
    dot8 v10,2
    ldr q8, [x1], #16
    ldr q9, [x10], #16
    dot8 v11,3
    ldr q0, [x8, #16]
    ldr q1, [x8, #48]
    ldr q2, [x8, #80]
    ldr q3, [x8, #112]
    ldr q4, [x9, #16]
    ldr q5, [x9, #48]
    ldr q6, [x9, #80]
    ldr q7, [x9, #112]
    ldr q10, [x11], #16
    add x8, x8, #128
    dot8 v12,0
    add x9, x9, #128
    dot8 v13,1
    fmul v11.4s, v8.4s, v9.s[0]
    fmul v12.4s, v8.4s, v9.s[1]
    dot8 v14,2
    fmul v13.4s, v8.4s, v9.s[2]
    fmul v14.4s, v8.4s, v9.s[3]
    dot8 v15,3
    subs w12, w12, #1
    fmul v0.4s, v8.4s, v10.s[0]
    fmul v1.4s, v8.4s, v10.s[1]
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    fmul v2.4s, v8.4s, v10.s[2]
    fmul v3.4s, v8.4s, v10.s[3]
    scvtf v18.4s, v18.4s
    scvtf v19.4s, v19.4s
    fmla v24.4s, v16.4s, v11.4s
    fmla v25.4s, v17.4s, v12.4s
    scvtf v20.4s, v20.4s
    scvtf v21.4s, v21.4s
    fmla v26.4s, v18.4s, v13.4s
    fmla v27.4s, v19.4s, v14.4s
    scvtf v22.4s, v22.4s
    scvtf v23.4s, v23.4s
    fmla v28.4s, v20.4s, v0.4s
    fmla v29.4s, v21.4s, v1.4s
    fmla v30.4s, v22.4s, v2.4s
    fmla v31.4s, v23.4s, v3.4s
    b.ne 2b
    movi v0.4s, 0
    mov x16, x4
    add x4, x4, #16
    .irp acc,24,25,26,27,28,29,30,31
    fadd v\acc\().4s, v\acc\().4s, v0.4s
    .endr
    .irp acc,24,25,26,27,28,29
    str q\acc, [x16]
    add x16, x16, x7
    .endr
    cmp w15, #7
    b.lo 3f
    str q30, [x16]
    add x16, x16, x7
    b.eq 3f
    str q31, [x16]
3:
    subs w6, w6, #1
    b.ne 1b
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
    ret
.size fun_q8_eight, .-fun_q8_eight

// FP16 conversion. Returns maximum absolute input bits for the range check.
// Source count is positive and divisible by 16.
.p2align 6
.global fun_half
.type fun_half, %function
fun_half:
    movi v16.4s, 0
    movi v17.4s, 0
1:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    add x0, x0, #64
    fabs v4.4s, v0.4s
    fabs v5.4s, v1.4s
    fcvtn v6.4h, v0.4s
    fcvtn v7.4h, v2.4s
    umax v16.4s, v16.4s, v4.4s
    umax v17.4s, v17.4s, v5.4s
    fabs v4.4s, v2.4s
    fabs v5.4s, v3.4s
    fcvtn2 v6.8h, v1.4s
    fcvtn2 v7.8h, v3.4s
    subs w2, w2, #16
    umax v16.4s, v16.4s, v4.4s
    umax v17.4s, v17.4s, v5.4s
    stp q6, q7, [x1], #32
    b.ne 1b
    umax v16.4s, v16.4s, v17.4s
    umaxv s0, v16.4s
    fmov w0, s0
    ret
.size fun_half, .-fun_half

// x0: source, x1: destination, x2: bias, w3: rows, w4: channels (multiple of 16).
.p2align 6
.global fun_relu_half
.type fun_relu_half, %function
fun_relu_half:
    movi v31.4s, 0
    movi v16.4s, 0
    movi v17.4s, 0
1:
    mov x5, x2
    mov w6, w4
2:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x5]
    ldp q6, q7, [x5, #32]
    add x0, x0, #64
    add x5, x5, #64
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    fmax v0.4s, v0.4s, v31.4s
    fmax v1.4s, v1.4s, v31.4s
    fmax v2.4s, v2.4s, v31.4s
    fmax v3.4s, v3.4s, v31.4s
    fcvtn v6.4h, v0.4s
    fcvtn v7.4h, v2.4s
    umax v16.4s, v16.4s, v0.4s
    umax v17.4s, v17.4s, v1.4s
    fcvtn2 v6.8h, v1.4s
    fcvtn2 v7.8h, v3.4s
    umax v16.4s, v16.4s, v2.4s
    umax v17.4s, v17.4s, v3.4s
    subs w6, w6, #16
    stp q6, q7, [x1], #32
    b.ne 2b
    subs w3, w3, #1
    b.ne 1b
    umax v16.4s, v16.4s, v17.4s
    umaxv s0, v16.4s
    fmov w0, s0
    ret
.size fun_relu_half, .-fun_relu_half
.section .note.GNU-stack,"",%progbits
