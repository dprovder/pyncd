---
tags: [meta, log]
status: done
date: 2026-12-02
---

# Naming a Tied Expression's Parameter Ports

## Task

The owner asked whether Vincent Abbott and Gioele Zardini's categorical neural algebra could
carry a weight-space programming language, and whether the `Para` construction they use gives
a foundation for describing how to *construct or modify* a network's parameters rather than
how it computes. The concrete work asked of this session was to push the fix for the
parameter-port identity problem, then run a comparative Jacobian experiment.

This log covers the fix. The experiment is separate and had not started when this was
written.

## Outcome

A tied expression's parameter ports now carry the slot's name and a stable order, so a caller
can bind a weight by name instead of by position. `tie_tapes` used to order the ports it
creates at a scope's domain by `UID._id`, which is random per process, and the port carried no
name at all. Compiling a parametrised two-layer network and binding `(X, W₁, W₂)` positionally
computed a different function from the original in 6 of 12 processes. With the fix, 12 of 12
agree.

## Features touched

- [[Para Category]] — extended. The tie pass is where a slot becomes a port, so the order of
  the ports is the order a caller binds arguments in.
- [[Show Grabbed Parameters]] — read. The slot names this relies on (`W_{Q}`, code form
  `weight_Q`) are minted there, by `parameter_name`.
- [[Invariants]] — extended. The determinism section gained a rule: where `_id` stands between
  a caller and a parameter, sort by the parameter's name.
- [[Utilities]] — read, for `uid._id` being random per process.

## Code changed

- `para/algebra/tie_tapes.py` — `ParameterPort`, `ParameterPorts`,
  `tie_tapes_with_ports`; `_order` and `_record_port`; `_sorted_wires` sorts by name.
- `para/validate_parameter_ports.py` — new. Five checks, including one that compiles and runs
  the tied expression with `torch`.
- `obsidian/06-practice/Invariants.md` — the determinism section.
- `obsidian/07-para/Para Category.md` — the port-order rule, under the new heading.

## What was learned

**A name on a `UID` does not reach the wire.** `survey` mints each slot's wire with
`hg.HypergraphObject(obj=operation.size)`, which carries the *array* and a fresh uid, so the
`DynamicName` on the slot is lost the moment the tape becomes wires. Anything that wants to
read a parameter's identity off a tied expression has to carry the name across explicitly.

**Name collisions are the normal case, not the exception.** Every `Linear` with no name gets
`DynamicName('L')`, so a stack of unnamed layers produces `weight_L` once per layer. A sort
keyed on the name alone is not a total order. The occurrence counter that separates them is
therefore load-bearing, and `weight_L[3]` is the address, not `weight_L`.

**A slot's occurrence is stable because `survey` is, even though `_id` is not.** `survey`
walks `tutil.type_search(Para.ParaMorphism, graph)`, whose traversal order is fixed by the
term structure, so the order slots are first seen in is the same in every process. The random
`_id` was never doing any work here; it was only the tie-break.

**`layer @ layer` on one object is weight tying, and `_layer() @ _layer()` is not.** Two calls
to a builder make two distinct layers with two slots; one object composed with itself reaches
one seed twice and `ShowGrabbedParameters`'s `_slots` memo returns one slot. A fixture written
carelessly tests the wrong one of these, and the first version of the occurrence check did
exactly that.

## Negative results

**Appending the name to the shared object was rejected.** An `Array` also has no `uid`, and
typing it would have shown up in tsncd, which mirrors `Array` field by field. A presentation
type at the call site, `ParameterPort`, keeps the mirror untouched and states the identity
where the caller needs it.

**Sorting by name alone was rejected**, for the collision reason above.

**Reporting only the sorted wires was rejected.** A caller can see the order but not which
port is which, so `tie_tapes_with_ports` returns both. An unnamed slot reports
`slot_name=None` rather than a synthesised label, because a synthesised name would look like
an identity and would not be stable.

## Verification

```
python para/validate_parameter_ports.py
  ok   named ports come out in name order
  ok   a repeated name is separated by its occurrence
  ok   a parameter the expression reaches twice grabs one slot
  ok   the order is the same in two processes
  ok   the tied expression computes what it did
all 5 parameter port checks passed

python validations/run_validations.py para/algebra/tie_tapes.py para/validate_parameter_ports.py
  5 passed, 1 failed
  the failure is repository:vault, and it predates this change: it reports three files under
  ../tsncd missing, because that sibling checkout is absent here. The same three fail with
  the change stashed.

python para/validate_loop_seeds.py     all indexed tape seed checks passed
python para/validate_backward.py       all ok
```

The numeric check was run over twelve separate processes before the fix (6 correct) and after
(12 correct), which is the measurement the validator's `the order is the same in two
processes` check stands for.

## Gaps

Closed: none from [[Open Gaps]]. The port-identity problem was not listed there.

Opened: a port still has no checkpoint path, because nothing in the repository loads a
checkpoint. `ParameterPort` has `slot_name`, `occurrence` and `array`, and `array` gives
shape and datatype. A `path` field belongs to a loader rather than to the tie pass, and
should be added with one.

## Follow-ups

1. The comparative Jacobian experiment, which is the reason the owner asked for the fix
   first.
2. A loader that maps a checkpoint's tensor names onto slot names, so that
   `ParameterPort.path` can be the checkpoint's own name.
3. The per-head weave, which builds a correct domain but compiles to the wrong rank, so a
   program woven over the head axis is not yet usable.
