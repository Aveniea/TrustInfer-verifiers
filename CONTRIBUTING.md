# Contributing to TrustInfer

Start with the [checker map](README.md#checker-map). For a bug, include
the paper ID, source symbol and a minimal synthetic example.

## Development workflow

1. Create a short-lived branch for one change. Separate formatting from
   changes to a detection rule.
2. Add a small test to the appropriate directory under [tests](tests/).
   For numerical comparisons include an example at the tolerance boundary.
   For sampling changes specify the eligible population and probability unit.
3. Format touched C, C++ and CUDA files with clang-format 19 using
   [the repository configuration](.clang-format). Use the same checker ID for
   source symbols, configuration keys, log labels and documentation.
4. Run the [Linux test suite](README.md#run-the-tests) and `git diff --check`.
   If a change affects a CUDA path, report whether it was compiled or run
   on a device. Mention any hardware you did not have access to.
5. Review the staged changes with `git diff --cached`. Only include files
   you have permission to share. Exclude model weights, enrolled references,
   private paths and identifiers, prompts, traces, credentials and local builds.

The automated workflow builds the CPU fixtures on Ubuntu and Windows. Runtime integration,
device scheduling and measured overhead need separate evidence.
