# ii_index_forms(x, y, f, r, v, w, n, m)
#
# Index shapes whose iterations are independent, so fuse_ii_loops must keep fusing them: a flattened grid written through a
# padded linear index, a column-major 2-D array from one flat index, two blocks in one array, a reversed index, and 2 x 2
# output blocks of an image.
#
# x: input array of length 2n * 2m
# y: output array of length 2n * 2m
# f: output array of length (n + 2) * (m + 2)
# r: output array of size n by m
# v: output array of length 2 * n
# w: output array of length n
# n: first grid size
# m: second grid size
function ii_index_forms(x, y, f, r, v, w, n, m)
    q = n * m
    ld = n + 2
    for k = 1:q
        i = mod(k - 1, n) + 1
        j = div(k - 1, n) + 1
        p = j * ld + i + 1
        a = x[k]
        f[p] = sin(a * a)
    end
    for k = 1:q
        i = div(k - 1, m) + 1
        j = mod(k - 1, m) + 1
        a = x[k]
        r[i, j] = cos(a * a)
    end
    for i = 1:n
        a = x[i]
        v[i] = a * a
        v[n + i] = a * a * a
    end
    for i = 1:n
        a = x[i]
        j = n - i + 1
        w[j] = sin(a * a)
    end
    # blocks of 2 x 2 in an image of side 2n by 2m
    side = 2 * n
    for k = 1:q
        i = mod(k - 1, n) + 1
        j = div(k - 1, n) + 1
        o = ((j - 1) * 2) * side + 2 * i - 1
        a = x[k]
        y[o] = a * a
        y[o + 1] = sin(a * a)
        y[o + side] = cos(a * a)
        y[o + side + 1] = a * a * a
    end
    return nothing
end
