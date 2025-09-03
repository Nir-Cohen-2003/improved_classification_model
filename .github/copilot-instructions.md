when using dataframe, use polars dataframes
when changing logic that creates a breaking change in one module, update all dependent modules accordingly and don't leave parts to handle the old logic. don't keep "fallback" option unless specifically requested.
when writing comments, explain the why, not the what.
in cases where somthing is supposed to be present, and it absence can cause downstream issues, crashing as early as possible is preferable.