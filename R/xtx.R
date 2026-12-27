# Only these two operations replace dense products in fastglm's Cholesky solver.
.xtx_ops <- function(x, family_code) {
    if (!family_code %in% c(3L, 7L)) stop("XtX supports binomial(logit) and poisson(log) only.")
    plan <- XtX::design_prepare(x)
    list(
        times = function(beta) as.vector(x %*% beta),
        moments = function(z, w) XtX::design_products(plan, y = z, w = w, outputs = c("xtwx", "xtwy"))
    )
}

# Reuse fastglm_fit and retain the formula metadata needed for prediction.
.xtx_fit <- function(cl, env, formula, data, family, contrasts, ...) {
    allowed <- c("start", "etastart", "mustart", "singular.ok")
    if (...length() && (is.null(...names()) || !all(...names() %in% allowed)))
        stop("Unsupported additional argument for the XtX backend.")
    if (!requireNamespace("XtX", quietly = TRUE) || !"design_products" %in% getNamespaceExports("XtX"))
        stop("Install a version of XtX with design_products() to use the XtX backend.")
    # Let glm handle subset, NA removal, weights and offsets. Stop before model.matrix.
    cl$method <- "model.frame"
    mf <- eval(cl, env)
    tt <- terms(mf)
    x <- XtX::design_matrix(tt, mf, contrasts.arg = contrasts)
    attr(x, "assign") <- x$setup$assign
    fit <- fastglm_fit(x, model.response(mf), family = family, control = cl$control,
                       weights = model.weights(mf), offset = model.offset(mf), start = eval(cl$start, env),
                       etastart = model.extract(mf, "etastart"), mustart = model.extract(mf, "mustart"),
                       intercept = attr(tt, "intercept") == 1L)
    if (!missing(data)) fit$data <- data
    structure(c(fit, list(model = mf, terms = tt, formula = formula, control = cl$control,
                          method = fastglm_fit, na.action = attr(mf, "na.action"),
                          contrasts = x$contrasts, xlevels = stats::.getXlevels(tt, mf),
                          backend = "xtx")), class = c(fit$class, "glm", "lm"))
}
