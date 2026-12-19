// Exercise both predictor branches using host-readable arrays.
#include "a6_projection.inc"
#include <assert.h>

// Verify that matching call indices can give different sampling decisions.
static void check_branch_sampling(void) {
    int cpu_only = 0, gpu_only = 0;
    ti_a6_projection_set_case(1);
    for (int i = 0; i < 10000; ++i) {
        const bool cpu = ti_a6_projection_select(TI_A6_CPU, 0);
        const bool gpu = ti_a6_projection_select(TI_A6_GPU, 0);
        cpu_only += cpu && !gpu;
        gpu_only += gpu && !cpu;
    }
    assert(cpu_only > 0 && gpu_only > 0);
    ti_a6_projection_end_case(1);
    ti_a6_projection_release();
}

int main(int argc, char **argv) {
    assert(argc == 2);
    if (strcmp(argv[1], "branch_sampling") == 0) {
        check_branch_sampling();
        return 0;
    }
    const bool mismatch = strcmp(argv[1], "mismatch") == 0 || strcmp(argv[1], "threshold") == 0 ||
                          strcmp(argv[1], "log_only") == 0;
    const bool sample = strcmp(argv[1], "skip") != 0;
    const float weights[] = {1, 2, -1, 0, 2, 1};
    const float input[] = {2, 1};
    // Changing one score gives a nonzero gap under either sign pattern.
    float observed[] = {4, mismatch ? -1.0f : -2.0f, 5};
    assert(!ti_a6_projection_select(TI_A6_CPU, 0));
    ti_a6_projection_set_case(1);
    assert(!ti_a6_projection_select(TI_A6_CPU, -1));
    assert(!ti_a6_projection_select(TI_A6_GPU, TI_A6_PROJ_LAYERS));
    assert(!ti_a6_projection_select((enum ti_a6_branch)2, 0));
    assert(!ti_a6_matrix_fits(INT64_MAX, 2));

    const enum ti_a6_branch branches[] = {TI_A6_CPU, TI_A6_GPU};
    const double *cached = NULL;
    for (int i = 0; i < 2; ++i) {
        const enum ti_a6_branch branch = branches[i];
        const bool selected = ti_a6_projection_select(branch, 0);
        assert(selected == sample);
        if (selected)
            ti_a6_projection_check(branch, 0, weights, input, observed, 2, 3, 1);
        assert(ti_a6_sample_eligible[branch] == 1);
        assert(ti_a6_sample_checked[branch] == (unsigned)sample);
        assert(ti_a6_proj_layers[0].weight == (sample ? weights : NULL));
        if (branch == TI_A6_CPU)
            cached = ti_a6_proj_layers[0].projected_weight;
        else
            assert(cached == ti_a6_proj_layers[0].projected_weight);
    }
    if (strcmp(argv[1], "mismatch") == 0) {
        // Verify that warnings preserve scores and allow further checks.
        assert(observed[1] == -1.0f && ti_a6_sample_case == 1);
        observed[1] = -2.0f;
        const bool selected = ti_a6_projection_select(TI_A6_CPU, 0);
        assert(selected);
        ti_a6_projection_check(TI_A6_CPU, 0, weights, input, observed, 2, 3, 1);
        assert(ti_a6_sample_checked[0] == 2 && ti_a6_proj_layers[0].projected_weight == cached);
    }
    ti_a6_projection_end_case(1);
    assert(ti_a6_sample_case == 0);
    if (strcmp(argv[1], "clean") == 0) {
        // A new request may reuse a layer's trusted projections for several input rows.
        const float inputs[] = {2, 1, 1, 2};
        const float scores[] = {4, -2, 5, 5, -1, 4};
        ti_a6_projection_set_case(2);
        const bool selected = ti_a6_projection_select(TI_A6_GPU, 0);
        assert(selected);
        ti_a6_projection_check(TI_A6_GPU, 0, weights, inputs, scores, 2, 3, 2);
        assert(cached == ti_a6_proj_layers[0].projected_weight);
        ti_a6_projection_end_case(2);
    }
    ti_a6_projection_release();
    assert(!ti_a6_proj_layers[0].weight && !ti_a6_proj_layers[0].projected_weight &&
           !ti_a6_proj_layers[0].signs && !ti_a6_proj_seed);
    return 0;
}
