/* Read uncompressed HDF5 data without going through the HDF5 library.

   HDF5 can only be used by one thread at a time, even to copy data from different
   files. For data that is stored as is (no filters, no type conversion), the library is
   only needed to look up where the data is. The bytes can then be read by any number of
   threads at once.

   direct_open calls HDF5 and needs the library lock, and so does direct_claim because it
   changes shared data. direct_read doesn't. All of them return 0 if successful. Otherwise the data must be read with netcdf-c, which
   also takes care of reporting errors. */
#ifndef DIRECT_READ_H
#define DIRECT_READ_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <hdf5.h>

/* H5Dchunk_iter has the final signature and reports correct offsets since 1.14.3 */
#if !defined(_WIN32) && H5_VERSION_GE(1, 14, 3) && !defined(H5_HAVE_PARALLEL)
#define HAS_DIRECT_READ 1
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define HAS_DIRECT_READ 0
#endif

/* reading many small pieces is not faster than HDF5 */
#define DIRECT_MIN_CHUNK_BYTES 65536
#define DIRECT_MAX_READ ((size_t)1 << 30)
#define DIRECT_NO_ADDRESS UINT64_MAX

typedef struct {
    int ndims;
    size_t itemsize;
    int chunked;
    hsize_t dims[H5S_MAX_RANK];
    hsize_t chunk[H5S_MAX_RANK];   /* equal to dims if not chunked */
    hsize_t nchunks[H5S_MAX_RANK]; /* number of chunks along each dimension */
    size_t total_chunks;
} direct_layout;

#if HAS_DIRECT_READ

typedef struct {
    const direct_layout *layout;
    uint64_t *address;
} direct_iter_data;

static int direct_chunk_cb(const hsize_t *offset, unsigned filter_mask, haddr_t addr,
                           hsize_t size, void *op_data)
{
    direct_iter_data *data = (direct_iter_data *)op_data;
    const direct_layout *l = data->layout;
    size_t index = 0;
    int i;
    (void)filter_mask;
    (void)size;
    for (i = 0; i < l->ndims; i++) {
        hsize_t n = offset[i] / l->chunk[i];
        if (n >= l->nchunks[i]) return H5_ITER_CONT; /* left over from a larger extent */
        index = index * l->nchunks[i] + n;
    }
    data->address[index] = (uint64_t)addr;
    return H5_ITER_CONT;
}

/* Get the layout of a dataset, and a file descriptor that the caller has to close. dev and
   ino identify the file that netcdf-c has opened, path could be a different file by now.
   The addresses of the chunks are only looked up if *address is NULL. */
static int direct_open(const char *path, const char *name, const char *alt_name, int ndims,
                       size_t itemsize, unsigned long long dev, unsigned long long ino,
                       direct_layout *l, uint64_t **address, size_t *naddress, int *fd)
{
    struct stat st;
    hid_t fapl = -1, file = -1, file_fapl = -1, fcpl = -1, dset = -1, dcpl = -1;
    hid_t space = -1, type = -1, native = -1;
    hsize_t userblock = 1, chunk_bytes;
    unsigned intent = 1;
    H5D_layout_t layout;
    void *handle = NULL;
    int i, ret = -1;

    H5E_BEGIN_TRY
    {
        /* This shares the file that netcdf-c has already opened, if the settings match. */
        if ((fapl = H5Pcreate(H5P_FILE_ACCESS)) < 0) goto done;
        if (H5Pset_fclose_degree(fapl, H5F_CLOSE_WEAK) < 0) goto done;
        if ((file = H5Fopen(path, H5F_ACC_RDONLY, fapl)) < 0) goto done;
        /* Not read-only if the file is also open for writing, HDF5 could have unwritten data */
        if (H5Fget_intent(file, &intent) < 0 || intent != H5F_ACC_RDONLY) goto done;
        if ((file_fapl = H5Fget_access_plist(file)) < 0) goto done;
        if (H5Pget_driver(file_fapl) != H5FD_SEC2) goto done;
        if ((fcpl = H5Fget_create_plist(file)) < 0) goto done;
        if (H5Pget_userblock(fcpl, &userblock) < 0 || userblock != 0) goto done;

        /* netcdf-c renames variables that have the name of an unrelated dimension */
        if ((dset = H5Dopen2(file, alt_name, H5P_DEFAULT)) < 0 &&
            (dset = H5Dopen2(file, name, H5P_DEFAULT)) < 0) goto done;
        if ((type = H5Dget_type(dset)) < 0) goto done;
        if (H5Tget_class(type) != H5T_INTEGER && H5Tget_class(type) != H5T_FLOAT) goto done;
        if ((native = H5Tget_native_type(type, H5T_DIR_DEFAULT)) < 0) goto done;
        if (H5Tequal(type, native) <= 0 || H5Tget_size(type) != itemsize) goto done;

        if ((space = H5Dget_space(dset)) < 0) goto done;
        if (H5Sget_simple_extent_ndims(space) != ndims) goto done;
        if (H5Sget_simple_extent_dims(space, l->dims, NULL) < 0) goto done;
        if ((dcpl = H5Dget_create_plist(dset)) < 0) goto done;
        if (H5Pget_nfilters(dcpl) != 0 || H5Pget_external_count(dcpl) != 0) goto done;

        l->ndims = ndims;
        l->itemsize = itemsize;
        l->total_chunks = 1;
        layout = H5Pget_layout(dcpl);
        if (layout == H5D_CHUNKED) {
            l->chunked = 1;
            if (H5Pget_chunk(dcpl, ndims, l->chunk) != ndims) goto done;
            chunk_bytes = itemsize;
            for (i = 0; i < ndims; i++) chunk_bytes *= l->chunk[i];
            if (chunk_bytes < DIRECT_MIN_CHUNK_BYTES) goto done;
        } else if (layout == H5D_CONTIGUOUS) {
            l->chunked = 0;
            for (i = 0; i < ndims; i++) l->chunk[i] = l->dims[i];
        } else {
            goto done;
        }
        for (i = 0; i < ndims; i++) {
            if (l->dims[i] == 0) goto done;
            l->nchunks[i] = (l->dims[i] - 1) / l->chunk[i] + 1;
            l->total_chunks *= l->nchunks[i];
        }

        if (*address == NULL) {
            size_t n;
            /* the addresses, followed by the number of bytes that were read of each chunk */
            uint64_t *a = (uint64_t *)calloc(l->total_chunks, 2 * sizeof(uint64_t));
            if (a == NULL) goto done;
            for (n = 0; n < l->total_chunks; n++) a[n] = DIRECT_NO_ADDRESS;
            if (l->chunked) {
                direct_iter_data data;
                data.layout = l;
                data.address = a;
                if (H5Dchunk_iter(dset, H5P_DEFAULT, direct_chunk_cb, &data) < 0) {
                    free(a);
                    goto done;
                }
            } else {
                haddr_t offset = H5Dget_offset(dset);
                if (offset != HADDR_UNDEF) a[0] = (uint64_t)offset;
            }
            *address = a;
            *naddress = l->total_chunks;
        }
        if (*naddress != l->total_chunks) goto done;

        if (H5Fget_vfd_handle(file, H5P_DEFAULT, &handle) < 0 || handle == NULL) goto done;
        if (fstat(*(int *)handle, &st) != 0) goto done;
        if ((unsigned long long)st.st_dev != dev || (unsigned long long)st.st_ino != ino) goto done;
        /* stays valid if another thread closes the Dataset */
        if ((*fd = dup(*(int *)handle)) < 0) goto done;
        ret = 0;
    done:
        if (native >= 0) H5Tclose(native);
        if (type >= 0) H5Tclose(type);
        if (space >= 0) H5Sclose(space);
        if (dcpl >= 0) H5Pclose(dcpl);
        if (dset >= 0) H5Dclose(dset);
        if (fcpl >= 0) H5Pclose(fcpl);
        if (file_fapl >= 0) H5Pclose(file_fapl);
        if (file >= 0) H5Fclose(file);
        if (fapl >= 0) H5Pclose(fapl);
    }
    H5E_END_TRY
    return ret;
}

static int direct_pread(int fd, char *buf, size_t n, uint64_t offset)
{
    while (n > 0) {
        ssize_t got = pread(fd, buf, n < DIRECT_MAX_READ ? n : DIRECT_MAX_READ, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return -1;
        buf += got;
        offset += (uint64_t)got;
        n -= (size_t)got;
    }
    return 0;
}

/* Read the part of one chunk that is selected by start and count. */
static int direct_read_chunk(int fd, const direct_layout *l, uint64_t address, const size_t *index,
                             const size_t *start, const size_t *count, char *out)
{
    size_t n[H5S_MAX_RANK], pos[H5S_MAX_RANK];
    size_t file_step[H5S_MAX_RANK], mem_step[H5S_MAX_RANK]; /* bytes between elements */
    size_t file_first = 0, mem_first = 0, span = 0, run = l->itemsize;
    int i, outer = l->ndims;
    char *tmp;

    for (i = l->ndims - 1; i >= 0; i--) {
        size_t chunk_start = index[i] * l->chunk[i];
        size_t lo = start[i] > chunk_start ? start[i] : chunk_start;
        size_t hi = start[i] + count[i];
        if (hi > chunk_start + l->chunk[i]) hi = chunk_start + l->chunk[i];
        n[i] = hi - lo;
        pos[i] = 0;
        file_step[i] = i == l->ndims - 1 ? l->itemsize : file_step[i + 1] * l->chunk[i + 1];
        mem_step[i] = i == l->ndims - 1 ? l->itemsize : mem_step[i + 1] * count[i + 1];
        file_first += (lo - chunk_start) * file_step[i];
        mem_first += (lo - start[i]) * mem_step[i];
        span += (n[i] - 1) * file_step[i];
    }
    span += l->itemsize;
    /* the innermost dimensions that are contiguous in the file and in memory */
    while (outer > 0 && file_step[outer - 1] == run && mem_step[outer - 1] == run) {
        outer--;
        run *= n[outer];
    }
    while (outer > 0 && n[outer - 1] == 1) outer--;
    if (outer == 0) return direct_pread(fd, out + mem_first, run, address + file_first);

    if (!l->chunked) return -1; /* could need much more memory than the result */
    if ((tmp = (char *)malloc(span)) == NULL) return -1;
    if (direct_pread(fd, tmp, span, address + file_first)) {
        free(tmp);
        return -1;
    }
    for (;;) {
        size_t file_pos = 0, mem_pos = mem_first;
        for (i = 0; i < outer; i++) {
            file_pos += pos[i] * file_step[i];
            mem_pos += pos[i] * mem_step[i];
        }
        memcpy(out + mem_pos, tmp + file_pos, run);
        for (i = outer - 1; i >= 0; i--) {
            if (++pos[i] < n[i]) break;
            pos[i] = 0;
        }
        if (i < 0) break;
    }
    free(tmp);
    return 0;
}

/* The first and last chunk along each dimension that contain selected data. */
static int direct_chunk_range(const direct_layout *l, const size_t *start, const size_t *count,
                              size_t *first, size_t *last)
{
    int i;
    for (i = 0; i < l->ndims; i++) {
        /* dimensions can be larger than the dataset if they are unlimited */
        if (count[i] == 0 || start[i] >= l->dims[i] || count[i] > l->dims[i] - start[i]) return -1;
        first[i] = start[i] / l->chunk[i];
        last[i] = (start[i] + count[i] - 1) / l->chunk[i];
    }
    return 0;
}

/* Go to the next chunk, returns 0 if there is none. */
static int direct_next_chunk(const direct_layout *l, const size_t *first, const size_t *last,
                             size_t *index)
{
    int i;
    for (i = l->ndims - 1; i >= 0; i--) {
        if (++index[i] <= last[i]) return 1;
        index[i] = first[i];
    }
    return 0;
}

static size_t direct_chunk_number(const direct_layout *l, const size_t *index)
{
    size_t n = 0;
    int i;
    for (i = 0; i < l->ndims; i++) n = n * l->nchunks[i] + index[i];
    return n;
}

/* Check if the selected data should be read directly. Not if a chunk was never written, or if
   data is read again that fits in the chunk cache of HDF5, which is faster than the file. */
static int direct_claim(const direct_layout *l, uint64_t *address, const size_t *start,
                        const size_t *count, size_t cache_size)
{
    size_t first[H5S_MAX_RANK], last[H5S_MAX_RANK], index[H5S_MAX_RANK];
    uint64_t *used = address + l->total_chunks;
    uint64_t chunk_bytes = l->itemsize, selected = l->itemsize;
    int i, pass, cached;

    if (direct_chunk_range(l, start, count, first, last)) return -1;
    for (i = 0; i < l->ndims; i++) {
        chunk_bytes *= l->chunk[i];
        selected *= count[i];
    }
    cached = l->chunked && chunk_bytes <= cache_size && selected <= cache_size;
    for (pass = 0; pass < 2; pass++) {
        memcpy(index, first, sizeof(index));
        do {
            size_t n = direct_chunk_number(l, index);
            uint64_t bytes = l->itemsize;
            if (address[n] == DIRECT_NO_ADDRESS) return -1;
            for (i = 0; i < l->ndims; i++) {
                size_t lo = index[i] * l->chunk[i], hi = lo + l->chunk[i];
                if (lo < start[i]) lo = start[i];
                if (hi > start[i] + count[i]) hi = start[i] + count[i];
                bytes *= hi - lo;
            }
            if (pass) used[n] = used[n] + bytes < chunk_bytes ? used[n] + bytes : chunk_bytes;
            else if (cached && used[n] + bytes > chunk_bytes) return -1;
        } while (direct_next_chunk(l, first, last, index));
    }
    return 0;
}

static int direct_read(int fd, const direct_layout *l, const uint64_t *address,
                       const size_t *start, const size_t *count, void *out)
{
    size_t first[H5S_MAX_RANK], last[H5S_MAX_RANK], index[H5S_MAX_RANK];

    if (direct_chunk_range(l, start, count, first, last)) return -1;
    memcpy(index, first, sizeof(index));
    do {
        uint64_t a = address[direct_chunk_number(l, index)];
        if (direct_read_chunk(fd, l, a, index, start, count, (char *)out)) return -1;
    } while (direct_next_chunk(l, first, last, index));
    return 0;
}

static void direct_close(int fd) { close(fd); }

#else

static int direct_open(const char *path, const char *name, const char *alt_name, int ndims,
                       size_t itemsize, unsigned long long dev, unsigned long long ino,
                       direct_layout *l, uint64_t **address, size_t *naddress, int *fd)
{ return -1; }
static int direct_claim(const direct_layout *l, uint64_t *address, const size_t *start,
                        const size_t *count, size_t cache_size)
{ return -1; }
static int direct_read(int fd, const direct_layout *l, const uint64_t *address,
                       const size_t *start, const size_t *count, void *out)
{ return -1; }
static void direct_close(int fd) {}

#endif
#endif
