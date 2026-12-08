// ============================================================================
// win_compat.h - POSIX file-I/O shims so nib's loaders compile on Windows.
//
// Included unconditionally by every loader TU. Windows path uses the MSVC
// CRT + Win32 file mapping (clang / MSVC STL); POSIX path keeps the platform
// calls via thin inline wrappers, so call sites are identical on both.
// POSIX names are inline functions, never macros, so member calls like
// f.open() are unaffected. MinGW toolchains are not supported (oldnames.h
// would collide with the POSIX names).
// ============================================================================
#pragma once

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <malloc.h>
#include <sys/stat.h>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string>

// MSVC CRT has no ssize_t; MinGW's <sys/types.h> typedefs one.
#if !defined(_SSIZE_T_DEFINED) && !defined(ssize_t)
typedef long long ssize_t;
#define _SSIZE_T_DEFINED
#endif

#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif

// Locked: stat carries the two fields nib reads (st_mode, st_size), always
// 64-bit sizes, so loader checks are bit-identical across platforms.
struct nib_stat_t {
    unsigned int st_mode;
    long long    st_size;
};

inline int nib_stat(const char * path, nib_stat_t * out) {
    struct _stat64 s;
    if (_stat64(path, &s) != 0) return -1;
    out->st_mode = s.st_mode;
    out->st_size = s.st_size;
    return 0;
}

inline int nib_fstat(int fd, nib_stat_t * out) {
    struct _stat64 s;
    if (_fstat64(fd, &s) != 0) return -1;
    out->st_mode = s.st_mode;
    out->st_size = s.st_size;
    return 0;
}

#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

inline int nib_open(const char * path, int flags) {
    // Binary mode always: POSIX open is binary by default, the CRT is not.
    // NB: named nib_open (not open) - CRT's open(const char*, int, ...) has
    // a varargs third parameter and makes 2-arg calls ambiguous.
    return _open(path, flags | _O_BINARY);
}
inline int nib_close(int fd) { return _close(fd); }
inline ssize_t nib_read(int fd, void * buf, size_t n) {
    // _read takes unsigned int; call sites loop on short reads.
    if (n > (size_t)INT_MAX) n = (size_t)INT_MAX;
    return (ssize_t)_read(fd, buf, (unsigned)n);
}

inline int setenv(const char * name, const char * value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value) == 0 ? 0 : -1;
}

// Pairs with _aligned_free on Windows (no plain-free guarantee, unlike
// POSIX posix_memalign). Free sites switch together: free_aligned64().
inline int posix_memalign(void ** out, size_t align, size_t size) {
    if (out == nullptr) return EINVAL;
    // POSIX contract: alignment must be a power-of-2 multiple of sizeof(void*).
    if (align < sizeof(void *) || (align & (align - 1)) != 0) return EINVAL;
    *out = _aligned_malloc(size ? size : 1, align);
    return *out ? 0 : ENOMEM;
}

// Whole-file read-only mapping (call sites always use PROT_READ|MAP_PRIVATE).
#ifndef PROT_READ
#define PROT_READ   0x1
#endif
#ifndef MAP_PRIVATE
#define MAP_PRIVATE 0x02
#endif
#ifndef MAP_FAILED
#define MAP_FAILED  ((void *)-1)
#endif

inline void * mmap(void * addr, size_t length, int prot, int flags, int fd, long long offset) {
    (void)addr; (void)prot; (void)flags;
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return MAP_FAILED;
    HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return MAP_FAILED;
    void * p = MapViewOfFile(m, FILE_MAP_READ,
                             (DWORD)((unsigned long long)offset >> 32),
                             (DWORD)(unsigned long long)offset,
                             length ? (SIZE_T)length : 0);
    CloseHandle(m); // the view keeps the mapping object alive
    return p ? p : MAP_FAILED;
}
inline int munmap(void * base, size_t length) {
    (void)length;
    if (base && base != MAP_FAILED) return UnmapViewOfFile(base) ? 0 : -1;
    return 0;
}

#else // POSIX

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct stat nib_stat_t;

inline int nib_stat(const char * path, nib_stat_t * out) { return stat(path, out); }
inline int nib_fstat(int fd, nib_stat_t * out) { return fstat(fd, out); }

// Thin forwarders so call sites are identical on both platforms. POSIX open
// is binary by default, so no mode handling is needed here.
inline int nib_open(const char * path, int flags) { return open(path, flags); }
inline int nib_close(int fd) { return close(fd); }
inline ssize_t nib_read(int fd, void * buf, size_t n) { return read(fd, buf, n); }

#endif // _WIN32
