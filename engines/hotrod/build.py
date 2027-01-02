#!/usr/bin/env python3
# build.py: one object of this engine, or the joined one. engine.cmake calls it; the compiler is Ruby's.
#   build.py obj  OUT.o SRC MODE   MODE: fetch | hip | exact | cpp
#   build.py join OUT.o OBJ...     one object in which only q4fast_check and q4fast_load are visible
# fetch: the kernels are patched in assembly (code_fetch.py), so that their own code is read before it is needed
# exact: no fused multiply-add, as these files are built in Ruby
import os, subprocess as sp, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); ROCM = os.environ.get('ROCM_PATH', '/opt/rocm')
CXX = ROCM + '/llvm/bin/clang++'
def run(*a):
    r = sp.run(a, capture_output=True, text=True)
    if r.returncode: sys.stderr.write(' '.join(a) + '\n' + r.stdout + r.stderr); sys.exit(1)
def main():
    what, out = sys.argv[1:3]; out = os.path.abspath(out); tmp = out[:-2]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if what == 'join':
        run('ld', '-r', '--force-group-allocation', '-o', tmp + '-all.o', *sys.argv[3:])
        run('objcopy', '--wildcard', '--keep-global-symbol=_Z12q4fast_check*', '--keep-global-symbol=_Z11q4fast_load*', tmp + '-all.o', out)
        os.remove(tmp + '-all.o'); return
    src, mode = sys.argv[3:5]; path = os.path.join(HERE, src); name = os.path.splitext(os.path.basename(src))[0]
    R = HERE + '/ruby'; L = ROOT + '/third_party/llama.cpp'
    inc = [os.path.dirname(path)] if os.path.dirname(src) not in ('fast', '') and not src.startswith('ruby/') else []
    inc += [HERE + '/plug'] if src.startswith('plug/') or mode == 'cpp' and src.startswith('fast/') else []
    if not src.startswith('ruby/'): inc += [HERE + '/fast']
    inc += [R + '/src/' + d for d in ('core', 'kernels', 'models/qwen3.8-27b', 'models/qwen4-35b-a3b', 'models/flint', 'models/muse-glimmer', 'models/clef')]
    inc += [R + '/ggml-cuda'] + [L + d for d in ('/ggml/include', '/include', '/common', '/ggml/src', '/ggml/src/ggml-cuda', '/vendor')]
    c = [CXX, '-DGGML_USE_CPU', '-DUSE_PROF_API=1', '-D__HIP_PLATFORM_AMD__=1', '-DNDEBUG', '-std=gnu++17', '-O3', '-fPIC', '-w',
         '-ffile-prefix-map=' + ROOT + '/=', '-fdebug-compilation-dir=.'] + ['-I' + i for i in inc] + ['-isystem', ROCM + '/include']
    if mode == 'cpp': run(*c, '-fopenmp=libomp', '-MD', '-MF', tmp + '.d', '-MT', out, '-c', path, '-o', out); return
    c += ['-DGGML_USE_HIP', '-D__HIP_ROCclr__=1', '--offload-arch=gfx906', '-Wno-pass-failed', '-cuid=q4' + name] + (['-ffp-contract=off'] if mode == 'exact' else [])
    c += ['-x', 'hip', '-c', path]
    if mode != 'fetch': run(*c, '-MD', '-MF', tmp + '.d', '-MT', out, '-o', out); return
    B = ROCM + '/llvm/bin/'
    run(*c, '--cuda-device-only', '-S', '-o', tmp + '.s')
    run(sys.executable, HERE + '/code_fetch.py', tmp + '.s', tmp + '-f.s')
    run(B + 'clang', '--target=amdgcn-amd-amdhsa', '-mcpu=gfx906', '-nogpulib', '-x', 'assembler', tmp + '-f.s', '-o', tmp + '.co')
    run(B + 'clang-offload-bundler', '-type=o', '-bundle-align=4096', '-targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx906',
        '-input=/dev/null', '-input=' + tmp + '.co', '-output=' + tmp + '.hipfb')
    run(*c, '--cuda-host-only', '-Xclang', '-fcuda-include-gpubinary', '-Xclang', tmp + '.hipfb', '-MD', '-MF', tmp + '.d', '-MT', out, '-o', out)
    for e in ('.s', '-f.s', '.co', '.hipfb'): os.remove(tmp + e)
main()
