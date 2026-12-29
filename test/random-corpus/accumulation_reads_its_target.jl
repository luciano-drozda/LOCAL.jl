# Silent wrong gradient, default flags (found v0.16.0). An accumulation reads the array that it adds to, at an index that can equal the target.
# The reverse sweep updates ab[1] and then reads ab[i] again for bb[i]: at i = 1 they are one element. stade_hvp is wrong too; the HVP check
# cannot see it, because its reference is the adjoint. A copy of a[1] in a local before the statement avoids it.
function accumulation_reads_its_target(a, b, n)
    for i = 1:n
        a[i] = a[i] + a[1] * b[i]
    end
    return nothing
end
