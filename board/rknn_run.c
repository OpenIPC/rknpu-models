/*
 * rknn_run: runs a precompiled .rknn on an RV1126/RV1109 with Rockchip's
 * runtime (airockchip/rknpu 1.7.7, the "mini" one is enough), for
 * scripts/board.py.
 *
 *   rknn_run <model.rknn> <list>
 *
 * Each line of <list> is "<out_prefix> <in0> [<in1> ...]": input k is filled
 * from file in<k>, uint8, one byte an element in the model's own layout,
 * passed through when the input is uint8 and converted by the runtime when it
 * is not (an int16 model's); output i is written to <out_prefix>.<i>.bin as
 * the runtime gives it, quantized (uint8, or int16 little-endian). For the
 * first line, each output's dims and quantization are printed:
 *
 *   output <i> '<name>': 1x<C>x<H>x<W> NCHW|NHWC type <t> scale <s> zp <z>
 *
 * type being rknn's (3 uint8, 4 int16), and the value (q - zp) * scale.
 *
 * and at the end "runs <n>, npu <ms> ms each on average". The model is
 * loaded once.
 *
 * The runtime is dlopen()ed (librknn_runtime.so exports the rknn_* calls), so
 * building this takes rknn_api.h alone:
 *   arm-linux-gnueabihf-gcc -O2 -I<dir of rknn_api.h> -o rknn_run rknn_run.c -ldl
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"

#define MAX_IO 8

static struct {
    __typeof__(rknn_init) *init;
    __typeof__(rknn_destroy) *destroy;
    __typeof__(rknn_query) *query;
    __typeof__(rknn_inputs_set) *inputs_set;
    __typeof__(rknn_run) *run;
    __typeof__(rknn_outputs_get) *outputs_get;
    __typeof__(rknn_outputs_release) *outputs_release;
} rk;

static int load_runtime(void) {
    void *lib = dlopen("librknn_runtime.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        return -1;
    }
    struct {
        void **fn;
        const char *name;
    } syms[] = {
        {(void **)&rk.init, "rknn_init"},
        {(void **)&rk.destroy, "rknn_destroy"},
        {(void **)&rk.query, "rknn_query"},
        {(void **)&rk.inputs_set, "rknn_inputs_set"},
        {(void **)&rk.run, "rknn_run"},
        {(void **)&rk.outputs_get, "rknn_outputs_get"},
        {(void **)&rk.outputs_release, "rknn_outputs_release"},
    };
    for (size_t i = 0; i < sizeof syms / sizeof syms[0]; i++)
        if (!(*syms[i].fn = dlsym(lib, syms[i].name))) {
            fprintf(stderr, "librknn_runtime.so has no %s\n", syms[i].name);
            return -1;
        }
    return 0;
}

static void *read_file(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (*size = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)*size)) && fread(buf, 1, (size_t)*size, f) != (size_t)*size) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    return buf;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s model.rknn list\n", argv[0]);
        return 2;
    }
    if (load_runtime())
        return 1;
    long msize = 0;
    void *model = read_file(argv[1], &msize);
    if (!model) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    rknn_context ctx;
    /* RKNN_PERF=1: the runtime's per-layer times after the first run, and
     * each step's own time (inputs_set, run, outputs_get) on average. */
    const int perf = getenv("RKNN_PERF") != NULL;
    int ret = rk.init(&ctx, model, (uint32_t)msize, perf ? RKNN_FLAG_COLLECT_PERF_MASK : 0);
    free(model);
    if (ret != RKNN_SUCC) {
        fprintf(stderr, "rknn_init: %d\n", ret);
        return 1;
    }
    rknn_input_output_num num;
    if (rk.query(ctx, RKNN_QUERY_IN_OUT_NUM, &num, sizeof num) != RKNN_SUCC ||
        num.n_input > MAX_IO || num.n_output > MAX_IO) {
        fprintf(stderr, "cannot query the tensors\n");
        return 1;
    }
    rknn_tensor_attr in[MAX_IO], out[MAX_IO];
    for (uint32_t i = 0; i < num.n_input + num.n_output; i++) {
        const int o = i >= num.n_input;
        rknn_tensor_attr *a = o ? &out[i - num.n_input] : &in[i];
        memset(a, 0, sizeof *a);
        a->index = o ? i - num.n_input : i;
        if (rk.query(ctx, o ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR, a, sizeof *a) !=
            RKNN_SUCC) {
            fprintf(stderr, "cannot query tensor %u\n", i);
            return 1;
        }
    }
    FILE *list = fopen(argv[2], "r");
    if (!list) {
        perror(argv[2]);
        return 1;
    }
    char line[2048];
    int runs = 0;
    double ms = 0, ms_in = 0, ms_run = 0, ms_out = 0;
    while (fgets(line, sizeof line, list)) {
        char *word[MAX_IO + 1];
        uint32_t nw = 0;
        for (char *t = strtok(line, " \t\r\n"); t && nw < MAX_IO + 1; t = strtok(NULL, " \t\r\n"))
            word[nw++] = t;
        if (!nw)
            continue;
        if (nw != num.n_input + 1) {
            fprintf(stderr, "a line wants a prefix and %u inputs\n", num.n_input);
            return 1;
        }
        const double t_in = now_ms();
        for (uint32_t k = 0; k < num.n_input; k++) {
            long size = 0;
            void *buf = read_file(word[k + 1], &size);
            if (!buf || size != (long)in[k].n_elems) {
                fprintf(stderr, "%s: want exactly %u bytes\n", word[k + 1], in[k].n_elems);
                return 1;
            }
            /* A uint8 input is passed through, its quantization the
             * identity (or the model's own normalization of the bytes); any
             * other is given as uint8 in the input's layout and converted
             * by the runtime. */
            const int pass = in[k].type == RKNN_TENSOR_UINT8;
            rknn_input ri = {.index = k, .buf = buf, .size = (uint32_t)size, .pass_through = pass,
                .type = pass ? in[k].type : RKNN_TENSOR_UINT8, .fmt = in[k].fmt};
            ret = rk.inputs_set(ctx, 1, &ri);
            free(buf);
            if (ret != RKNN_SUCC) {
                fprintf(stderr, "rknn_inputs_set: %d\n", ret);
                return 1;
            }
        }
        rknn_output ro[MAX_IO];
        memset(ro, 0, sizeof ro);
        for (uint32_t i = 0; i < num.n_output; i++)
            ro[i].index = i;
        const double t0 = now_ms();
        ms_in += t0 - t_in;
        if ((ret = rk.run(ctx, NULL)) != RKNN_SUCC) {
            fprintf(stderr, "run: %d\n", ret);
            return 1;
        }
        const double t1 = now_ms();
        if ((ret = rk.outputs_get(ctx, num.n_output, ro, NULL)) != RKNN_SUCC) {
            fprintf(stderr, "outputs_get: %d\n", ret);
            return 1;
        }
        const double t2 = now_ms();
        ms += t2 - t0;
        ms_run += t1 - t0;
        ms_out += t2 - t1;
        if (perf && runs == 0) {
            rknn_perf_detail d;
            if (rk.query(ctx, RKNN_QUERY_PERF_DETAIL, &d, sizeof d) == RKNN_SUCC && d.perf_data)
                printf("%s\n", d.perf_data);
        }
        for (uint32_t i = 0; i < num.n_output; i++) {
            char path[1100];
            snprintf(path, sizeof path, "%s.%u.bin", word[0], i);
            FILE *f = fopen(path, "wb");
            if (!f || fwrite(ro[i].buf, 1, ro[i].size, f) != ro[i].size || fclose(f)) {
                perror(path);
                return 1;
            }
            if (runs == 0) {
                const rknn_tensor_attr *a = &out[i];
                /* dims are innermost first: {W, H, C, N}, or {C, W, H, N} for NHWC */
                const int nhwc = a->fmt == RKNN_TENSOR_NHWC;
                /* The scale of a dynamic fixed point tensor is 2^-fl. */
                const float scale = a->qnt_type == RKNN_TENSOR_QNT_DFP
                                        ? (a->fl >= 0 ? 1.0f / (float)(1u << a->fl)
                                                      : (float)(1u << -a->fl))
                                        : a->scale;
                printf("output %u '%s': 1x%ux%ux%u %s type %d scale %g zp %u\n", i, a->name,
                    nhwc ? a->dims[0] : a->dims[2], nhwc ? a->dims[2] : a->dims[1],
                    nhwc ? a->dims[1] : a->dims[0], nhwc ? "NHWC" : "NCHW", (int)a->type, scale,
                    a->qnt_type == RKNN_TENSOR_QNT_DFP ? 0u : a->zp);
            }
        }
        rk.outputs_release(ctx, num.n_output, ro);
        runs++;
    }
    fclose(list);
    printf("runs %d, npu %.2f ms each on average\n", runs, runs ? ms / runs : 0.0);
    if (perf && runs) {
        rknn_perf_run pr;
        if (rk.query(ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof pr) == RKNN_SUCC)
            printf("perf: last run %.2f ms by the runtime\n", pr.run_duration / 1e3);
        printf("perf: inputs_set %.2f, run %.2f, outputs_get %.2f ms on average\n",
            ms_in / runs, ms_run / runs, ms_out / runs);
    }
    rk.destroy(ctx);
    return 0;
}
