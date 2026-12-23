# Core Review Guideline

For reviewers and reviewing advisors, not for feature or refactoring iterations.
Same RFC 2119 keywords as `CLAUDE.md`; `CLAUDE.md` names when this file applies.

## What a review covers, in this order

A review judges the diff against `CLAUDE.md` first and the usual concerns after; a finding names the rule it breaks.

1. **Narration**: every comment, doc line and prose the diff adds that says what the code does, what it replaced or why an edit was made, and every name that needs a comment (§2, §5).
2. **Simplicity**: lines, functions, types, settings or tests that can be deleted with the same user-visible result; code that re-implements what the codebase, the standard library or a vendored dependency already has (named); an abstraction before its second use (§2).
3. **GR4 rules**: shape of code, naming, struct layout, placement, errors and threads, the GR4 conventions (§2–§4, §6, §7).
4. **Correctness and tests**: behaviour against the request and the `qa_` contract; a test that still passes with its feature line reverted is fixed or deleted (§8).
5. **Security, safety and dependencies**: the sections below.
6. **Performance**: hot paths against their `bm_` figures (§2 measured quality).

## Dependencies

Every new external dependency needs the author's approval, is pinned, and is declared once (`gr4_declare_dependency()` in `CMakeLists.txt`; `DEPENDENCIES.md` follows it, checked by `cmake/lint_dependencies.cmake`).

- **Core** (`core/`, `meta/`): the standard library and the dependencies already vendored only.
  An addition MUST be justified by its licence, maintenance record, transitive dependencies, added size and include reach (`devtools/code-metrics.sh`), security history,
  and why writing it here is worse.
- **Leaves** (`blocks/`, `algorithm/`, `devtools/`): a one-line reason.
- A dependency moving from a leaf into the core is reviewed as a core addition.

## Security and safety

Performance first: trust inside, guard at the project boundary.

- Interior code relies on its invariants: `assert` and `std::unreachable()` for programmer errors, no defensive checks.
- Every project boundary MUST bound its input sizes, reject path escapes, never throw, report through `std::expected`, tags or messages and `gr::log`,
  and turn raw input into checked types once ("parse, don't validate").
- A change that adds or widens a boundary names it in the commit message;
  the reviewer checks the five properties above for it.
