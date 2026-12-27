# ii_digit_alias(x, y, z, n)
#
# Guard kernel for the mixed-radix part of the independence proof: two indices that look like a digit split and repeat elements.
# The first loop's digits move with the inner loop too. The second splits i - 2, which is negative for i = 1: div truncates and
# mod floors, so that i = 1 and i = 3 give one element.
#
# x: input array of length n
# y: output array of length n + 2
# z: output array of length n + 2
# n: number of points
function ii_digit_alias(x, y, z, n)
    m = 3
    for i = 1:n
        a = x[i]
        for j = 1:2
            y[div(i + j - 1, m) * m + mod(i + j - 1, m) + 1] = sin(a * a)
        end
    end
    for i = 1:n
        b = x[i]
        z[div(i - 2, 2) * 2 + mod(i - 2, 2) + 1] = sin(b * b)
    end
    return nothing
end
