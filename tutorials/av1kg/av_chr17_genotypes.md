# 1000 Genomes chr17 Genotype Calls from AnVIL

An interactive guide for acquiring and exploring chr17 genotype data from the 1000 Genomes Project using the AnVIL cloud platform.

------------------------------------------------------------------------

## Setup

``` r
library(AnVILGCP)
library(AnVIL)
library(dplyr)

Sys.setenv("GOOGLE_PROJECT" = "terra-3d54feb9")
avworkspace("landmarkanvil2/BiocOWAI")
```

------------------------------------------------------------------------

## Step 1 — List all available tables

``` r
avtables()
```

| Table                 | Count |
|-----------------------|-------|
| anvil_biosample       | 3202  |
| subject               | 3202  |
| anvil_donor           | 3202  |
| plink_file_wide       | 2854  |
| sequencing_file       | 8634  |
| sample_set            | 64    |
| file_inventory        | 11493 |
| population_descriptor | 3202  |
| anvil_project         | 1     |
| workspace_attributes  | 5     |
| sample                | 3202  |
| sequencing_dataset    | 126   |
| anvil_activity        | 23    |
| anvil_file            | 11493 |
| anvil_dataset         | 1     |

------------------------------------------------------------------------

## Step 2 — Get chr17 PLINK datasets

``` r
plink_tbl <- avtable("plink_file_wide")
chr17_plink <- plink_tbl %>%
  filter(`pfb:chromosome` == "17") %>%
  select(plink_file_wide_id, `pfb:chromosome`, `pfb:psam`, `pfb:pgen`, `pfb:pvar`)

cat("chr17 PLINK datasets:", nrow(chr17_plink), "\n")
```

**Result: 124 datasets** — each links to `.psam`, `.pgen`, `.pvar` files via DRS URIs.

------------------------------------------------------------------------

## Step 3 — Query the file inventory

``` r
inv_tbl <- avtable("file_inventory")
chr17_inv <- inv_tbl %>%
  filter(grepl("17[.]pgen|17[.]pvar", `pfb:file_inventory_name`))

cat("chr17 genotype files:", nrow(chr17_inv), "\n")
```

**Result: 248 files** — 124 `.pgen` (genotype) + 124 `.pvar` (variant).

------------------------------------------------------------------------

## Step 4 — Explore populations

``` r
pop_tbl <- avtable("population_descriptor")
pop_counts <- pop_tbl %>% count(`pfb:population_descriptor`, sort = TRUE)
print(pop_counts)
```

31 populations across 5 super-populations (AFR, AMR, EAS, EUR, SAS).

------------------------------------------------------------------------

## Step 5 — Link samples to subjects and populations

``` r
sample_tbl <- avtable("sample")
subject_tbl <- avtable("subject")

sample_pop <- sample_tbl %>%
  inner_join(
    subject_tbl %>% select(subject_id, `pfb:subject_id`),
    by = c("pfb:subject_id" = "subject_id")
  ) %>%
  inner_join(
    pop_tbl %>% select(`pfb:subject_id`, `pfb:population_descriptor`, `pfb:population_label`),
    by = c("pfb:subject_id" = "pfb:subject_id")
  )

cat("Total samples:", nrow(sample_pop), "\n")
```

------------------------------------------------------------------------

## Data structure summary

| File type       | Extension | Contents                   |
|-----------------|-----------|----------------------------|
| Sample metadata | `.psam`   | Sample IDs, phenotypes     |
| Genotype data   | `.pgen`   | PLINK 2.0 binary genotypes |
| Variant info    | `.pvar`   | Variant positions, alleles |

### DRS URI format

```         
drs://drs.anv0:v2_<uuid>
```

Resolves to `gs://<bucket>/<path>` within the AnVIL compute environment.

------------------------------------------------------------------------

## Complete workflow

``` r
# 1. Connect
library(AnVILGCP); library(AnVIL); library(dplyr)
Sys.setenv("GOOGLE_PROJECT" = "terra-3d54feb9")
avworkspace("landmarkanvil2/BiocOWAI")

# 2. List tables
avtables()

# 3. chr17 PLINK datasets
chr17_plink <- avtable("plink_file_wide") %>%
  filter(`pfb:chromosome` == "17")

# 4. chr17 files
chr17_inv <- avtable("file_inventory") %>%
  filter(grepl("17[.]pgen|17[.]pvar", `pfb:file_inventory_name`))

# 5. Population info
pop_tbl <- avtable("population_descriptor")

# 6. Sample info
sample_tbl <- avtable("sample")
subject_tbl <- avtable("subject")
```

------------------------------------------------------------------------

## Next steps

1.  Install `PlinkFile` or `plinkR` to read `.pgen`/`.pvar` files
2.  Convert PLINK format to VCF using PLINK or bcftools
3.  Use `VariantAnnotation::readVcf()` to load genotype calls in R
4.  Use `GenomicRanges` for region-based queries

------------------------------------------------------------------------

## Resources

- [AnVIL R Package](https://bioconductor.org/packages/AnVIL/)
- [1000 Genomes Project](https://www.internationalgenome.org/)
- [PLINK 2.0](https://www.cog-genomics.org/plink/2.0/)
- [VariantAnnotation](https://bioconductor.org/packages/VariantAnnotation/)
