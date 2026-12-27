test_that("XtX uses the same GLM solver on factor interactions", {
    skip_if_not_installed("XtX", "0.0.1.6")
    old <- options("fastglm.backend")
    on.exit(options(old))
    set.seed(42)
    d <- data.frame(x = rnorm(2000), g = gl(10, 200), w = sample(1:3, 2000, TRUE))
    for (fam in list(binomial(), poisson())) {
        d$y <- if (fam$family == "binomial") rbinom(2000, 1, plogis(d$x)) else rpois(2000, exp(.2*d$x))
        for (cov in c("estimate", "previous")) {
            run <- function(key) {
                options(fastglm.backend = key)
                fastglm(y ~ x*g, data = d, family = fam, weights = w, method = "llt", covariance = cov)
            }
            a <- run("native")
            b <- run("xtx")
            expect_s3_class(b$x, "xtx_matrix")
            expect_equal(coef(b), coef(a))
            expect_equal(vcov(b), vcov(a))
            expect_equal(b$iter, a$iter)
            expect_equal(b$deviance, a$deviance)
            expect_equal(predict(b, d[1:7, ]), predict(a, d[1:7, ]))
        }
    }
    expect_error(fastglm(y ~ x, data = d, family = poisson()), "llt")
    expect_error(fastglm(y ~ x, data = d, method = "llt"), "binomial")
})

test_that("XtX and native fits use the same formula rows and offsets", {
    skip_if_not_installed("XtX", "0.0.1.6")
    old <- options("fastglm.backend")
    on.exit(options(old))
    d <- mtcars
    d$wt[1] <- NA
    b <- c(0, 0)
    run <- function(key) {
        options(fastglm.backend = key)
        fastglm(carb ~ wt, data = d, family = poisson(), subset = cyl != 6,
                offset = log(hp), na.action = na.omit, method = "ldlt", start = b)
    }
    native <- run("native")
    xtx <- run("xtx")
    expect_equal(rownames(xtx$model), rownames(native$model))
    expect_equal(coef(xtx), coef(native))
    expect_equal(vcov(xtx), vcov(native))
    expect_equal(xtx$null.deviance, native$null.deviance)
})
