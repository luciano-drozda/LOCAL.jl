# ii_shared_elem(x, y, z, n)
#
# Guard kernel for fuse_ii_loops: two loops in which different iterations write one element. Every fusing kind runs the loop's
# adjoint in forward order, so fusing either loop gives the adjoint of the wrong iteration the element.
#
# x: input array of length n
# y: output array of length 1, overwritten by every iteration
# z: output array of length n + 1, z[i + 1] overwritten by the next iteration
# n: number of points
function ii_shared_elem(x, y, z, n)
    for i = 1:n
        a = x[i]
        y[1] = sin(a * a)
    end
    for i = 1:n
        b = x[i]
        z[i] = b * b
        z[i + 1] = b * b * b
    end
    return nothing
end
