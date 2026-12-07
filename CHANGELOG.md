# Study log

- The initial protocol fixes the simulation design, methods, and decision rules before main results are generated.
- The initial main run exposed numerical cancellation in the spline GCV effective-degrees-of-freedom calculation when two training covariates were approximately 1.68 × 10⁻¹¹ apart. Independent high-precision Reinsch calculations confirmed that the original implementation could produce both invalid traces and plausible but inaccurate traces at extreme knot spacings. The corrective work uses the same natural cubic smoothing-spline objective, precommitted λ grid, GCV rule and extrapolation. All spline results will be refitted from their original training and test streams.
