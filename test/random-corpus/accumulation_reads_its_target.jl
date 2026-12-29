# An accumulation reads the array that it adds to, at an index that can equal the target (found v0.16.0, fixed v0.16.1).
# The reverse sweep updated ab[1] and then read ab[i] again for bb[i]: at i = 1 they are one element, and the gradient was wrong.
# The reverse sweep now reads a copy of ab[i].
function accumulation_reads_its_target(a, b, n)
    for i = 1:n
        a[i] = a[i] + a[1] * b[i]
    end
    return nothing
end
