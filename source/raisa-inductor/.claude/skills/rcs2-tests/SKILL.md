---
name: rcs2-tests
description: Apply the runtime/rcs2 C++ test conventions when writing or modifying tests under `runtime/rcs2/test/`. Use the dependency-free `RCS_*` macros, `DeviceBuffer`/`Stream` RAII wrappers, and goto-cleanup pattern from `test/test_helpers.hpp`. Apply when adding a new test, refactoring an existing test, or debugging test failures in this project.
---

# runtime/rcs2 C++ Test Conventions

The runtime/rcs2 test suite is hand-rolled, dependency-free, and uses a single helper header. Do **not** introduce gtest, catch2, doctest, or any other framework — this is an explicit project constraint.

## Repository locations

- Test source: `runtime/rcs2/test/test_<name>.cpp`
- Shared helpers: `runtime/rcs2/test/test_helpers.hpp` (header-only, all the pieces below)
- The Engine API being tested: `runtime/rcs2/src/engine.hpp`

If a new helper (macro, RAII wrapper, or utility) is needed, add it to `test_helpers.hpp` rather than duplicating it across test files.

## Building & running

```bash
cd raisa-inductor/runtime/rcs2
cmake -S . -B build -DUSING_CMODEL=ON
cmake --build build
./build/test_engine          # from runtime/rcs2/, so ../../artifacts/... resolves
```

`enable_testing()` is already in `CMakeLists.txt`; register new tests with `add_test(NAME <name> COMMAND <name> WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})` so `ctest` runs them from the right cwd.

## Required pieces for every test

### 1. TestContext + globals

`TestContext g_test_ctx;` is defined once in the test `.cpp` and declared `extern` in `test_helpers.hpp`. Each test function sets `g_test_ctx.current_test` to its own name and clears `g_test_ctx.this_test_failed = false` at entry. `main()` checks `g_test_ctx.any_failed` to decide the process exit code.

### 2. RAII wrappers (defined in test_helpers.hpp)

- `DeviceBuffer engine_ref, size_t` — calls `devMalloc` in ctor, `devFree` in dtor. On failure, the ctor records the failure in `g_test_ctx` and leaves `ptr_ == nullptr`; the dtor then becomes a no-op. Use `dev.get()` to read, `dev.release()` to take ownership.
- `Stream()` — calls `txStreamCreate` / `txStreamDestroy`. Same failure-recording behavior.

These prevent the two most common bugs in the old hand-rolled test: silently ignored `devMalloc`/`launch` return values, and `txStream_t` leaking on the error path.

### 3. Macros

- `RCS_CHECK(cond, fmt, ...)` — fatal, prints `[<test>][<file>:<line>] CHECK failed: …` and `goto cleanup`.
- `RCS_CHECK_RC(expr)` — fatal, captures `txError_t`, prints `rc=%d`, and `goto cleanup`.
- `RCS_EXPECT_NEAR_FP16(got, ref, tol)` — non-fatal, records the mismatch in the flags but does **not** goto, so the loop completes and reports every failing element.

All three rely on a `cleanup:` label in the calling test function and on `g_test_ctx` being in scope.

### 4. CRITICAL: variables-at-top rule

The `RCS_CHECK` / `RCS_CHECK_RC` macros use `goto cleanup;`. C++ rejects a `goto` that jumps over a variable declaration with a non-trivial constructor/destructor. **All variables with non-trivial ctors must be declared at the top of the test function, before the first `RCS_CHECK` / `RCS_CHECK_RC` call.** PODs can be assigned in place. After the declaration block, the rest of the function is "work" code that the macros can safely skip over.

This is the single biggest gotcha. If the build fails with "jump to label 'cleanup' crosses initialization of …", restructure the test to move declarations above the first RCS_* call.

### 5. Test function shape

```cpp
static void test_xxx(Engine& engine) {
    g_test_ctx.current_test = "test_xxx";
    g_test_ctx.this_test_failed = false;
    std::printf("[ RUN  ] %s\n", g_test_ctx.current_test);

    // --- all non-trivial declarations here ---
    constexpr size_t N = ...;
    DeviceBuffer a(engine, N);
    std::vector<uint8_t> host(N, ...);
    Stream stream;
    // ...

    // --- work (macros can goto cleanup from here) ---
    RCS_CHECK(a.get() != nullptr, "devMalloc returned null");
    RCS_CHECK_RC(engine.copyFromCPU(a.get(), host.data(), N));
    // ...

cleanup:
    std::printf("[ %s ] %s\n",
                g_test_ctx.this_test_failed ? "FAIL" : "OK  ",
                g_test_ctx.current_test);
}
```

### 6. main() shape

```cpp
int main() {
    std::srand(0xC0FFEEu);   // fixed seed so failures are reproducible
    const std::string model_path = "../../artifacts/subgraph-0/node_0_0";
    Engine engine(model_path);

    test_xxx(engine);
    test_yyy(engine);

    if (g_test_ctx.any_failed) {
        std::fprintf(stderr, "Engine test FAILED\n");
        return 1;
    }
    std::printf("Engine test passed\n");
    return 0;
}
```

## Rules / gotchas

- **Never ignore `txError_t` returns.** Wrap every `Engine` API call in `RCS_CHECK_RC` (or check the result via `RCS_CHECK` for the `DeviceBuffer` / `Stream` ctor).
- **Never `return 1;` mid-test.** It skips dtor cleanup of the RAII wrappers. Use `RCS_CHECK` / `RCS_CHECK_RC` (which goto cleanup and let dtors run) or fall through to the `cleanup:` label.
- **Never overwrite `devFree` results into a single variable.** Each `DeviceBuffer` dtor captures its own rc and logs a warning — do not consolidate.
- **Always assert on kernel output, never just print.** The original `test_engine.cpp` only printed `ref vs got` and never failed; this is the bug that `RCS_EXPECT_NEAR_FP16` exists to prevent. Use a generous tolerance: `5e-3f` absolute is enough to absorb FP16 ULP rounding (FP16 ULP at exp=1 is 2^-9 ≈ 2e-3) while still catching real kernel bugs.
- **Seed `std::rand()`** in `main()` so a failure is reproducible.
- **`RCS_ASSERT` (from `src/engine.hpp`) is `exit(-1)` and is not safe for in-test assertions** — it would skip cleanup of all subsequent buffers and the stream. Use the `RCS_*` macros from `test_helpers.hpp` instead.
- **Use the `RCS_` prefix on all test-side macros and globals** to avoid collision with CTest's `CHECK` and other potential future imports.
- **If a test prints `[ FAIL ]`, the test still ran to the end** (cleanup ran, all RAII dtors fired). The non-zero exit code from `main()` is the only signal ctest needs.

## Canonical reference

`runtime/rcs2/test/test_engine.cpp` is the canonical example. Read it before writing a new test — it shows the two-test pattern (`test_memcpy_round_trip` + `test_kernel_launch_add`) and the variable-at-top structure.

## When this skill should fire

Invoke this skill when:
- Adding a new test file under `runtime/rcs2/test/`
- Refactoring or extending an existing test in that directory
- Debugging a test-engine failure and needing to know the expected output format (`[ RUN ]` / `[ OK ]` / `[ FAIL ]`) or the variable-at-top rule

Do **not** invoke it for production code in `src/`, for Python tests under `test/test_compiler.py` or `test/test_llm_block.py` (those have a different style), or for CMake changes outside of test registration.
