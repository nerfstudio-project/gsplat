# Development

## Installation

Clone the repository and submodules with

```bash
git clone --recurse-submodules URL
```

For CUDA development, it is recommend to install with `BUILD_NO_CUDA=1`, which
will disable compiling during pip install, and instead use JIT compiling on your
first run. The benefit of JIT compiling is that it does incremental compiling as
you modify your cuda code so it is much faster than re-compile through pip. Note
the JIT compiled library can be found under `~/.cache/torch_extensions/py*-cu*/`.

```bash
BUILD_NO_CUDA=1 pip install -e .[dev]
```

If you won't touch the underlying CUDA code, you can just install with compiling:

```bash
pip install -e .[dev]
```

## Protect Main Branch over Pull Request

It is recommended to commit the code into the main branch as a PR over a hard push, as the PR would protect the main branch if the code break tests but a hard push won't. Also squash the commits before merging the PR so it won't span the git history.

The current tests that will be triggered by PR:

- `.github/workflows/core_tests.yml`: Black formating. Pytests.
- `.github/workflows/doc.yml`: Doc build.

Because we check code formatting in CI, it is recommend to run the formatting
script before committing code:

```bash
lint/format-code.sh
```

To check formatting without modifying files, use:

```bash
lint/format-code.sh --check
```

After cloning the repository, run the bootstrap script to initialize it for development, including the pre-commit formatting hook:

```bash
./bootstrap.sh
```

The automatic PR checks run on CPU runners. They compile the 3DGS backward
kernel with CCCL 3.4.0 and inspect its PTX. Run CUDA tests locally as well.

```bash
pytest tests/  # check for all tests
pytest tests/test_basic.py  # check for a single test file.
pytest -sv  # mirror the GPU CI (all tests live under tests/)
```

Note that `pytest` recognizes and runs all functions named as `test_*`, so you should name the test functions in this pattern. See `test_basic.py` as an example.

### Pre-merge CCCL 3.4 GPU test

A repository maintainer or admin other than the author can authorize a GPU
run by manually dispatching **GPU Tests** on the exact reviewed commit. Review
the entire change first, including workflows, actions, submodules and build
scripts. Only stage trusted code on an upstream branch restricted to maintainers.
Keep access to the self-hosted runner restricted outside the workflow.
The ordinary debug and release jobs run only on upstream `main`.

Confirm the PR is open, ready for review (not a draft) and targets `main`.
Set `pr` to the PR number and run these commands from the reviewed checkout.
They create a new upstream branch only if the reviewed commit is still current.

```bash
upstream=nerfstudio-project/gsplat
sha=$(git rev-parse HEAD)
branch="ci/cccl-pr-$pr-$sha"
test "$sha" = "$(gh api "repos/$upstream/pulls/$pr" --jq .head.sha)" &&
  gh api "repos/$upstream/git/refs" -f ref="refs/heads/$branch" -f sha="$sha" &&
  gh workflow run gpu_tests.yml --repo "$upstream" --ref "$branch"
```

The hosted job verifies the dispatcher's role and checks the staged SHA against
the open PR targeting `main`. The GPU job tests the pinned wheel without mounting
the shared caches. Before merging, verify **CCCL 3.4.0 / 3DGS GPU tests** passed
on the current head. The wheel must load both native renderers with JIT disabled
and pass all 26 selected cases, including 23 channels and the
64-channel fallback. Update the expected test IDs in the workflow when the
matrix changes. If the head changes, review and stage it again.
For a retry, dispatch the same reviewed branch again or rerun all jobs.

## Build the Doc Locally

If you want to contribute to the doc, here is the way to build it locally. The source code of the doc can be found in `docs/source` and the built doc will be in `_build/`. If you are interested in contributing with the doc, here are some examples on documentation: [viser](https://github.com/nerfstudio-project/viser/tree/main/docs/source), [nerfstudio](https://github.com/nerfstudio-project/nerfstudio/tree/main/docs), [nerfacc](https://github.com/KAIR-BAIR/nerfacc/tree/master/docs/source).

```bash
pip install -e .[dev]
pip install -r docs/requirements.txt
sphinx-build docs/source _build 
```

## Clangd setup (for Neovim)

[clangd](https://clangd.llvm.org/) is a nice tool for providing completions,
type checking, and other helpful features in C++. It requires some extra effort
to get set up for CUDA development, but there are fortunately only three steps
here.

**First,** we should install a `clangd` extension for our IDE/editor.

For Neovim+lspconfig users, this is very easy, we can simply install `clangd`
via Mason and add a few setup lines in Lua:

```lua
require("lspconfig").clangd.setup{
    capabilities = capabilities
}
```

**Second,** we need to generate a `.clangd` configuration file with the current
CUDA path argument.

Make sure you're in the right environment (with CUDA installed), and then from
the root of the repository, you can run:

```sh
echo "# Autogenerated, see .clangd_template\!" > .clangd && sed -e "/^#/d" -e "s|YOUR_CUDA_PATH|$(dirname $(dirname $(which nvcc)))|" .clangd_template >> .clangd
```

**Third,** we'll need a
[`compile_comands.json`](https://clang.llvm.org/docs/JSONCompilationDatabase.html)
file.

If we're working on PyTorch bindings, one option is to generate this using
[`bear`](https://github.com/rizsotto/Bear):

```sh
sudo apt update
sudo apt install bear

# From the repository root, 3dgs-exercise/.
#
# This will save a file at 3dgs-exercise/compile_commands.json, which clangd
# should be able to detect.
bear -- pip install -e gsplat/

# Make sure the file is not empty!
cat compile_commands.json
```

Alternatively: if we're working directly in C (and don't need any PyTorch
binding stuff), we can generate via CMake:

```sh
# From 3dgs-exercise/csrc/build.
#
# This will save a file at 3dgs-exercise/csrc/build/compile_commands.json, which
# clangd should be able to detect.
cmake .. -DCMAKE_EXPORT_COMPILE_COMMANDS=on

# Make sure the file is not empty!
cat compile_commands.json
```

<!-- 
**Known issues**

- The torch extensions include currently raises an error:
  `In included file: use of undeclared identifier 'noinline'; did you mean 'inline'?` -->
