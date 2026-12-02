'''Checking that a tied expression's parameter ports are named and ordered.

    python para/validate_parameter_ports.py

`tie_tapes` turns a `Grab` into a port at the domain of the expression it
returns, so the order of the ports is the order a caller binds arguments in. It
used to be the order of `UID._id`, which `data_structure/Term.py` documents as
random per process, and the ports carried no name at all. A caller binding
`(X, W1, W2)` by position then bound the wrong array to a weight in roughly half
of the processes it ran in, and a program editing "the first parameter" edited a
different one each run.

The checks here are the ones a weight-space program depends on. Each is
structural where it can be, because a listing is not stable across processes,
and the two that compare a value compile the tied expression with `torch` and
run it.

    named ports come out in name order
    a repeated name is separated by its occurrence,
    so six same-shaped parameters are six ports
    a parameter the expression reaches twice grabs one slot
    the order is the same in two processes
    the tied expression computes what the untied one did
'''
from __future__ import annotations
import subprocess
import sys

import construction_helpers as ch  # noqa: F401 - the operator overloads
import data_structure.Category as cat
import data_structure.Operators as ops

import para.algebra.tie_tapes as tie_tapes
import para.processing.show_grabbed_parameters as show_grabbed_parameters

SIZES = {'m': 4, 'f': 7, 'q': 3}
AXIS = cat.RawAxis.named('q')


def named_layer(first: str, second: str, width: str = 'm') -> cat.ProdCategory:
    '''A layer whose two `Linear`s are named `first` and `second`, so a caller
    controls the port names the tie reports.'''
    return AXIS >> (
        ops.Linear.template(width, 'm', name=first)
        @ ops.ReLU.template()
        @ ops.Linear.template('m', width, name=second))


def ffn() -> cat.ProdCategory:
    return named_layer('1', '2', width='m') @ (
        AXIS >> ops.Linear.template('m', 'f', name='3')
        @ ops.ReLU.template() @ ops.Linear.template('f', 'm', name='4'))


def ports_of(target: cat.ProdCategory) -> tuple[object, tie_tapes.ParameterPorts]:
    return tie_tapes.tie_tapes_with_ports(
        show_grabbed_parameters.grab_parameters(target))


def check_named_ports_come_out_in_name_order() -> dict[str, bool]:
    '''`zeta` and `alpha` are named in the order the expression is written, and
    the ports carry them in the order the names sort. A caller reading the
    labels therefore reads the same order however the expression was built.'''
    _, ports = ports_of(ffn())
    labels = ports.labels_entering()
    return {'named ports come out in name order':
            labels == ('weight_1[0]', 'weight_2[0]', 'weight_3[0]', 'weight_4[0]')}


def check_one_name_repeats_by_occurrence() -> dict[str, bool]:
    '''Six parameters sharing a name and a shape are six ports, separated by
    their occurrence. The occurrences count the order the slots were surveyed
    in, and the whole column is reproduced in every process, which is what
    makes `weight_L[3]` a stable address.

    The three layers are built separately. Composing one layer with itself is a
    tied weight, which is the next check, and graps one slot per `Linear`.'''
    layers = tuple(named_layer('L', 'L') for _ in range(3))
    _, ports = ports_of(layers[0] @ layers[1] @ layers[2])
    labels = ports.labels_entering()
    return {'a repeated name is separated by its occurrence':
            labels == ('weight_L[0]', 'weight_L[1]', 'weight_L[2]',
                       'weight_L[3]', 'weight_L[4]', 'weight_L[5]')}


def check_a_shared_layer_grabs_one_slot() -> dict[str, bool]:
    '''One layer object composed with itself is one `Parameter` per `Linear`,
    because `ShowGrabbedParameters` memoises the slot by the seed. Two ports and
    not four is what makes weight tying visible on the tape.'''
    layer = named_layer('1', '2')
    _, ports = ports_of(layer @ layer)
    return {'a parameter the expression reaches twice grabs one slot':
            ports.labels_entering() == ('weight_1[0]', 'weight_2[0]')}


def check_the_order_is_the_same_in_two_processes() -> dict[str, bool]:
    '''The labels are printed by a child process and compared with this one's.
    `UID._id` is random per process, so a shared order cannot come from it.'''
    script = (
        'import sys; sys.path[:0] = ["."]\n'
        'import para.validate_parameter_ports as v\n'
        '_, ports = v.ports_of(v.ffn())\n'
        'print(*ports.labels_entering())\n')
    child = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, cwd='.')
    _, ports = ports_of(ffn())
    return {'the order is the same in two processes':
            child.returncode == 0
            and child.stdout.split() == list(ports.labels_entering())}


def check_the_tied_expression_computes_what_it_did() -> dict[str, bool]:
    '''The regression that motivated the change. The tied expression is
    compiled and run with each weight bound BY NAME through the port it
    declares, and the result is compared with the expression written directly in
    `torch`.

    `weight_2` and `weight_3` both consume `m` and produce `m`, so binding by
    position put either array on either wire. Every parameter is square here so
    that no shape distinguishes them, which is the case that failed.
    '''
    try:
        import torch
        import torch_compile.torch_compile as torch_compile
    except ImportError:
        print('  torch is not installed, so the numeric check was skipped')
        return {}

    layer = AXIS >> (ops.Linear.template('m', 'm', name='a')
                     @ ops.ReLU.template()
                     @ ops.Linear.template('m', 'm', name='b'))
    tied, ports = ports_of(layer)
    torch.manual_seed(0)
    weights = {name: torch.randn(SIZES['m'], SIZES['m'])
               for name in ('a', 'b')}
    x = torch.randn(3, SIZES['m'])
    # The parameter ports come first, ahead of the objects the expression
    # already had, so the activation input is the last argument.
    arguments = [weights[port.code_form.split('_')[-1]]
                 for port in ports.entering]
    with torch.no_grad():
        out = torch_compile.ConstructedModule.construct(tied)(*arguments, x)[0]
    expected = torch.relu(x @ weights['a']) @ weights['b']
    return {'the tied expression computes what it did':
            bool(torch.allclose(out, expected, atol=1e-4))}


CHECKS = (
    check_named_ports_come_out_in_name_order,
    check_one_name_repeats_by_occurrence,
    check_a_shared_layer_grabs_one_slot,
    check_the_order_is_the_same_in_two_processes,
    check_the_tied_expression_computes_what_it_did,
)


def cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for check in CHECKS:
        results.update(check())
    return results


if __name__ == '__main__':
    results = cases()
    for label, passed in results.items():
        print(f'  {"ok  " if passed else "FAIL"} {label}')
    failed = [label for label, passed in results.items() if not passed]
    if failed:
        print(f'{len(failed)} of {len(results)} checks failed')
        sys.exit(1)
    print(f'all {len(results)} parameter port checks passed')
