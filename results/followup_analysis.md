# Follow-up analysis

## Round-1 repair by program length (MBPP bug programs)

Length = non-blank lines of LoRA's round-1 output (proxy).

| Lines | n | Baseline | LoRA | QLoRA |
|---|---|---|---|---|
| <=3 | 342 | 45.9% | 82.7% | 79.2% |
| 4-6 | 428 | 44.9% | 69.6% | 68.5% |
| 7-10 | 438 | 32.2% | 64.8% | 60.5% |
| >10 | 275 | 17.5% | 52.7% | 49.1% |

Note: the final pass rate (<= 3 rounds) is reported; rounds 2-3 add under 1 point for LoRA.

## LoRA vs QLoRA discordant programs

LoRA-only fixes: 135 ({'operator': 45, 'boundary': 29, 'variable': 34, 'operator+variable': 12, 'boundary+variable': 6, 'boundary+operator+variable': 4, 'boundary+operator': 5})
QLoRA-only fixes: 89 ({'variable': 28, 'operator': 30, 'boundary': 16, 'operator+variable': 10, 'boundary+variable': 3, 'boundary+operator+variable': 1, 'boundary+operator': 1})
In the LoRA-only fixes QLoRA returned the code unchanged in round 1 for 12 and edited it (still failing) for 123.

## Case studies: LoRA fixes in round 1, QLoRA does not

### MBPP task 472 (boundary, line 2: range(min(l), max(l) + 1) -> range(min(l), max(l)); first error AssertionError)

**LoRA (round 1, passes)**
```python
def check_Consecutive(l):
    return sorted(l) == list(range(min(l), max(l) + 1))
```

**QLoRA (round 1, fails; unchanged=True)**
```python
def check_Consecutive(l):
    return sorted(l) == list(range(min(l), max(l)))
```

### MBPP task 340 (operator, line 2: > -> >=; first error AssertionError)

**LoRA (round 1, passes)**
```python
def sum_three_smallest_nums(lst):
    return sum(sorted([x for x in lst if x > 0])[:3])
```

**QLoRA (round 1, fails; unchanged=True)**
```python
def sum_three_smallest_nums(lst):
    return sum(sorted([x for x in lst if x >= 0])[:3])
```

### MBPP task 14 (operator, line 2: * -> +; first error AssertionError)

**LoRA (round 1, passes)**
```python
def find_Volume(l, b, h):
    return l * b * h / 2
```

**QLoRA (round 1, fails; unchanged=False)**
```python
def find_Volume(l, b, h):
    return l * b * h
```

## Round-2 unchanged outputs: genuine no-ops versus copied failed edits

| System | failing after R1 | R1 no-op | R1 edited | no-op repeated in R2 | edit copied in R2 | R2 unchanged total | R3 byte-identical to R2 |
|---|---|---|---|---|---|---|---|
| baseline | 986 | 480 | 506 | 473 | 393 | 866 | 864 |
| lora | 484 | 37 | 447 | 35 | 354 | 389 | 389 |
| qlora | 539 | 41 | 498 | 40 | 409 | 449 | 447 |

A round-1 no-op (or any output repeated byte-for-byte) reproduces its prompt, so it is a genuine greedy fixed point. An edited-but-failing program receives a new prompt in round 2; copying it back is the model's choice.

## Baseline no-ops that changed later

Task 371 (operator, line 8: - -> +): round 1 unchanged (RecursionError), solved in round 2.

```python
def smallest_missing(A, left_element, right_element):
    if left_element > right_element:
        return left_element
    mid = left_element + (right_element - left_element) // 2
    if A[mid] == mid:
        return smallest_missing(A, mid + 1, right_element)
    else:
        return smallest_missing(A, left_element, mid - 1)
```

Baseline round-1 no-ops: 480; of these 7 produced a different program in round 2.

## HumanEval generate-then-repair: unchanged first repairs (failed drafts only)

| System | failed drafts | first repair unchanged | repaired |
|---|---|---|---|
| baseline | 80 | 45 (56.2%) | 7 |
| lora | 151 | 146 (96.7%) | 0 |
| qlora | 162 | 156 (96.3%) | 0 |

## Training-set arithmetic

Level 1: 4207 run, 3665 fail a test, 1876 kept (cap 3 per task and bug type).
Level 2: 2691 run, 2672 fail a test, 865 kept (cap 3 per task).
Total: 6898 run, 6337 fail, 2741 kept.
