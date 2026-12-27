# ii_moving_bound(x, y, n)
#
# Guard kernel for the independence proof: the inner loop's bounds move with the outer variable, so that y[j - i + 1] is y[1]
# in every iteration, although the index names i with a nonzero coefficient.
#
# x: input array of length n
# y: output array of length 1
# n: number of points
function ii_moving_bound(x, y, n)
    for i = 1:n
        a = x[i]
        for j = i:i
            y[j - i + 1] = sin(a * a)
        end
    end
    return nothing
end
