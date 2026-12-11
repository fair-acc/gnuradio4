#include <cstdio>
#include <cstdlib>

#if defined(__GLIBCXX__)
#include <cxxabi.h>
#include <typeinfo>

// replaces libstdc++'s default handler, whose demangler adds about 56 kB to a static image
namespace __gnu_cxx {
void __verbose_terminate_handler() {
    if (const std::type_info* thrown = abi::__cxa_current_exception_type(); thrown != nullptr) {
        std::fprintf(stderr, "terminate called after throwing %s\n", thrown->name());
    } else {
        std::fputs("terminate called without an active exception\n", stderr);
    }
    std::abort();
}
} // namespace __gnu_cxx
#endif
