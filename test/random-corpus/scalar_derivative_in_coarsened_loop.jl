# scalar_derivative_in_coarsened_loop(z, s, c, n)
#
# The adjoint adds into the derivative of the scalar c, which is a 1-element device array, and coarsen = 2 gives that loop a twin. The host probes
# both kernels with launch = false. It passed `cb[1]`, a number, so CUDA could not compile the kernel (v0.18.1). The default options were not affected.
#
# z: array of length n
# s: length-1 output
# c: scalar
# n: number of elements, and of passes
function scalar_derivative_in_coarsened_loop(z, s, c, n)
    for tk1 = 1:n
        for i = 1:n
            s[1] = s[1] + c * z[i]
        end
    end
    return nothing
end
