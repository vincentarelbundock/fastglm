# Rscript benchmarks/benchmark-xtx.R [rows] [repetitions]
library(fastglm)
args <- commandArgs(TRUE)
n <- if (length(args)) as.integer(args[1]) else 1000000L
reps <- if (length(args) > 1) as.integer(args[2]) else 5L
stopifnot(n >= 1000, reps > 0, packageVersion("XtX") >= "0.0.1.6")
options(xtx.threads = 1L)
invisible(fastglm_threads(1L))
set.seed(42)
d <- as.data.frame(matrix(rnorm(n * 10), n))
names(d) <- paste0("x", 1:10)
d$y <- rbinom(n, 1, plogis(0.3 * d$x1 - 0.2 * d$x2))
with_factor <- function(k) {
    g <- factor(sample.int(k, n, replace = TRUE))
    slope <- rnorm(k, 0.3, 0.1)
    eta <- slope[g] * d$x1 - 0.2 * d$x2
    data.frame(y = rbinom(n, 1, plogis(eta)), x1 = d$x1, x2 = d$x2, g)
}
compare <- function(label, f, data, p, family = binomial()) {
    old <- options("fastglm.backend")
    on.exit(options(old))
    b <- numeric(p)
    run <- function(backend) {
        options(fastglm.backend = backend)
        fit <- fastglm(f, data = data, family = family, method = "llt", start = b,
                       tol = 1e-10, maxit = 100L, covariance = "previous")
        stopifnot(fit$converged, identical(inherits(fit$x, "xtx_matrix"), backend == "xtx"))
        list(beta = coef(fit), V = vcov(fit), iter = fit$iter, dev = fit$deviance)
    }
    a <- run("native")
    z <- run("xtx")
    stopifnot(isTRUE(all.equal(a, z, tolerance = 1e-8)), a$iter == z$iter)
    gc()
    times <- microbenchmark::microbenchmark(native = run("native"), xtx = run("xtx"),
                                            times = reps, control = list(order = "inorder"))
    ms <- tapply(times$time / 1e6, times$expr, median)
    out <- data.frame(label, n, p, reps, iter = a$iter, beta_err = max(abs(a$beta - z$beta)),
                      cov_err = max(abs(a$V - z$V)), native_ms = ms[["native"]],
                      xtx_ms = ms[["xtx"]], speedup = ms[["native"]] / ms[["xtx"]])
    print(out, row.names = FALSE)
    invisible(out)
}
compare("logit numeric", y ~ ., d, 11)
compare("logit 10 levels", y ~ x1 * g + x2, with_factor(10), 21)
compare("logit 50 levels", y ~ x1 * g + x2, with_factor(50), 101)
po <- with_factor(50)
po$y <- rpois(n, exp(.3 * po$x1 - .2 * po$x2))
compare("Poisson 50 levels", y ~ x1 * g + x2, po, 101, poisson())
