#pragma once

#define TRUSTINFER_A4_HOST
#include "check.inc"

static decltype(&a4_begin_sparse_compute) cpu_begin;
static decltype(&trustinfer_a4_post_compute) cpu_check;

static bool bind_cpu(decltype(cpu_begin) begin, decltype(cpu_check) check) {
    cpu_begin = begin;
    cpu_check = check;
    return cpu_begin && cpu_check;
}
