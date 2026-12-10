"""Ordered RAE2822 surface points from an SU2 mesh (AIRFOIL marker)."""
import sys
import numpy as np


def read_su2(path):
    lines = open(path).read().split('\n')
    pts, markers, i = None, {}, 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith('NPOIN='):
            n = int(s.split('=')[1].split()[0])
            pts = np.array([list(map(float, lines[i + 1 + k].split()[:2])) for k in range(n)])
            i += n
        elif s.startswith('MARKER_TAG='):
            tag = s.split('=')[1].strip()
            n = int(lines[i + 1].split('=')[1])
            markers[tag] = [tuple(map(int, lines[i + 2 + k].split()[1:3])) for k in range(n)]
            i += n + 1
        i += 1
    return pts, markers


def ordered_loop(edges):
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    start = edges[0][0]
    loop, prev, cur = [start], None, start
    while True:
        cand = [v for v in nxt[cur] if v != prev]
        prev, cur = cur, cand[0]
        if cur == start:
            return loop
        loop.append(cur)


if __name__ == '__main__':
    pts, markers = read_su2(sys.argv[1])
    loop = ordered_loop(markers['AIRFOIL'])
    xy = pts[loop]
    te = int(np.argmax(xy[:, 0]))
    xy = np.roll(xy, -te, axis=0)
    np.savetxt(sys.argv[2], xy, fmt='%.10f')
    print(len(xy), 'points; TE', xy[0], 'LE', xy[np.argmin(xy[:, 0])])
    print('points with x > 0.999:', xy[xy[:, 0] > 0.999])
