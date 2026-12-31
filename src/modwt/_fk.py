"""Fejér-Korovkin scaling filters (Nielsen 2001).

Source: the R package waveslim 1.8.4, ``wave.filter('fkN')``, Copyright
1997-2015 Brandon Whitcher, Rigorous Analytics Ltd., BSD-3-clause (notice in
NOTICE.md). Values originally from M. Nielsen, "On the construction and
frequency localization of finite orthogonal quadrature filters", Journal of
Approximation Theory 108 (2001) 36-52.

The stored waveslim values are short of full double precision, so each filter
was moved by the smallest amount that makes it exactly orthonormal with a
wavelet filter summing to zero (Gauss-Newton, minimum-norm steps). Largest
change per filter: fk4 1.6e-9, fk6 2.5e-9, fk8 8.0e-10, fk14 9.2e-13,
fk22 5.6e-7 (waveslim's fk22 misses the zero-sum condition by ~1e-5).
waveslim has no fk18, so neither does this table.
Orientation: Percival & Walden, as in waveslim.
"""

FEJER_KOROVKIN = {
    "fk4": (
        0.6539275539886266,
        0.7532724944206264,
        0.053179227197920974,
        -0.04616571323407885,
    ),
    "fk6": (
        0.42791503099557726,
        0.8129196447664512,
        0.3563695095576146,
        -0.14643867881781064,
        -0.07717775936664441,
        0.04062581523790701,
    ),
    "fk8": (
        0.34923811200124183,
        0.7826836196738387,
        0.47526513480436766,
        -0.09968332764920303,
        -0.15997809701501944,
        0.04310666775368324,
        0.042581631395957484,
        -0.01900017859177137,
    ),
    "fk14": (
        0.2603717692917761,
        0.6868914772389642,
        0.6115546539585958,
        0.051421654142864606,
        -0.2456139281612795,
        -0.04857533908587735,
        0.12428256092069796,
        0.022226739622629884,
        -0.06399737303881521,
        -0.005074372549906304,
        0.029779711589980766,
        -0.003297479152512682,
        -0.009270613374408345,
        0.0035141009703851065,
    ),
    "fk22": (
        0.19389573294770446,
        0.5894526750880587,
        0.6700844976290657,
        0.21563035054433913,
        -0.22802922646115334,
        -0.16446522311474815,
        0.11154865236295307,
        0.11015569429022973,
        -0.06608495992308577,
        -0.07184121296416603,
        0.04354190008192964,
        0.04477567146126105,
        -0.02974332218978362,
        -0.025970430028484037,
        0.0202840027453319,
        0.01296473332257918,
        -0.012886406153470763,
        -0.004838024141708716,
        0.0071732829444234635,
        0.00036184640690514145,
        -0.0026773727973672724,
        0.0008807003222815467,
    ),
}
