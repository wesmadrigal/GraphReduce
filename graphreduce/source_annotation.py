"""Training-only, bounded numeric, categorical and lexical source annotations."""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def payload_plan(sample, *, structural, original, max_numeric=4, max_text=4):
    """Bounded, label-free field plan; retain compact context for row interactions."""
    numeric, compact, text = [], [], []
    for ordinal, name in enumerate(sample):
        if name in structural:
            continue
        values = sample[name].dropna()
        if len(values) < 2 or values.nunique() < 2:
            continue
        coverage = len(values) / max(1, len(sample))
        if pd.api.types.is_numeric_dtype(values):
            numeric.append((name in original, -coverage, ordinal, name))
        elif not pd.api.types.is_datetime64_any_dtype(values):
            strings = values.astype(str)
            length, count = float(strings.str.len().mean()), strings.nunique()
            if count <= 20:
                entropy = -(
                    strings.value_counts(normalize=True)
                    * np.log(strings.value_counts(normalize=True))
                ).sum()
                compact.append((-float(entropy) * coverage, ordinal, name))
            if name not in original or length >= 80:
                text.append((length < 80, -coverage, ordinal, name))
    return dict(
        numeric=[r[-1] for r in sorted(numeric)[:max_numeric]],
        compact=[r[-1] for r in sorted(compact)[:2]],
        text=[r[-1] for r in sorted(text)[:max_text]],
    )


def documents(frame, columns):
    if not columns:
        return [""] * len(frame)
    fields = [
        frame[c].fillna("").astype(str).str.slice(0, 1024).tolist() for c in columns
    ]
    # Generic ordinal markers preserve field roles without schema-name tokens.
    return [
        " ".join(f"field{i} {value}" for i, value in enumerate(row) if value)
        for row in zip(*fields)
    ]


class SourceAnnotation:
    def fit(self, frame, *, plan):
        self.plan, self.levels = plan, {}
        for name in plan["compact"]:
            values = frame[name].fillna("").astype(str)
            counts = (
                values.value_counts().rename_axis("value").reset_index(name="count")
            )
            self.levels[name] = (
                counts.sort_values(["count", "value"], ascending=[False, True])
                .value.head(3)
                .tolist()
            )
        self.vectorizer = self.reducer = None
        if plan["text"]:
            vocabulary = TfidfVectorizer(
                max_features=8192,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.995,
                sublinear_tf=True,
                strip_accents="unicode",
                dtype=np.float32,
            )
            try:
                matrix = vocabulary.fit_transform(documents(frame, plan["text"]))
            except ValueError as error:
                if not any(
                    s in str(error)
                    for s in ("empty vocabulary", "After pruning", "max_df corresponds")
                ):
                    raise
            else:
                dimensions = min(12, matrix.shape[0] - 1, matrix.shape[1] - 1)
                if dimensions > 0:
                    self.vectorizer = vocabulary
                    self.reducer = TruncatedSVD(
                        n_components=dimensions, random_state=0, n_iter=5
                    ).fit(matrix)
        self.audit = dict(
            plan=plan,
            fit_rows=len(frame),
            compact_levels=self.levels,
            vocabulary_size=len(self.vectorizer.vocabulary_)
            if self.vectorizer is not None
            else 0,
            lexical_dimensions=len(self.reducer.components_)
            if self.reducer is not None
            else 0,
            max_characters_per_field=1024,
            max_fields=4,
            pretrained=False,
            labels_used=False,
            schema_names_are_tokens=False,
        )
        return self

    def transform(self, frame):
        result = {}
        for number, name in enumerate(self.plan["numeric"]):
            result[f"number{number}"] = pd.to_numeric(
                frame[name], errors="coerce"
            ).to_numpy(dtype=float, na_value=np.nan)
        for number, (name, levels) in enumerate(self.levels.items()):
            values = frame[name].fillna("").astype(str)
            for k, level in enumerate(levels):
                result[f"category{number}_{k}"] = values.eq(level).to_numpy(dtype=float)
            result[f"category{number}_other"] = (~values.isin(levels)).to_numpy(
                dtype=float
            )
        if self.reducer is not None:
            dense = self.reducer.transform(
                self.vectorizer.transform(documents(frame, self.plan["text"]))
            )
            for k in range(dense.shape[1]):
                result[f"lexical{k}"] = dense[:, k]
        return (
            pd.DataFrame(result, index=frame.index)
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )
