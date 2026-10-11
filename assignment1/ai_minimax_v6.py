"""Independent v6: incremental threats, bounded VCF proof, PVS and LMR.

Protocol-v1, standard library only, arbitrary 3 <= K <= N. No opponent source
or opening-book data is used. Candidate truncation makes quiet search selective;
only immediate wins and distinct completion-square forks are exact proofs.
"""
import time

NAME = 'MiniMax v6 VCF+PVS'
MATE = 100_000_000
INF = 200_000_000


class _Timeout(Exception):
    pass


class GomokuAI:
    MAX_DEPTH = 18
    ROOT_WIDTH = 16
    WIDTH = 10
    QDEPTH = 4
    USE_LMR = True
    VCF_DEPTH = 12
    VCF_FRACTION = 0.12
    TIME_FRACTION = 0.90
    USE_TT = True
    USE_PVS = True
    MAX_TT = 100_000
    MAX_LINE_CACHE = 100_000

    def __init__(self, player_id, board_size, win_length):
        if player_id not in (1, 2) or not 3 <= win_length <= board_size:
            raise ValueError('Expected player 1/2 and 3 <= K <= N')
        self.player_id, self.n, self.k = player_id, board_size, win_length
        self.size = board_size * board_size
        self.lines = []
        self.cell_lines = [[] for _ in range(self.size)]
        n = self.n
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for r in range(n):
                for c in range(n):
                    if 0 <= r-dr < n and 0 <= c-dc < n:
                        continue
                    cells = []
                    rr, cc = r, c
                    while 0 <= rr < n and 0 <= cc < n:
                        cells.append(rr*n+cc)
                        rr, cc = rr+dr, cc+dc
                    if len(cells) >= self.k:
                        lid = len(self.lines)
                        self.lines.append(tuple(cells))
                        for pos, cell in enumerate(cells):
                            self.cell_lines[cell].append((lid, 1 << pos))
        self.windows = {length: tuple(((1 << self.k)-1) << i
                                     for i in range(length-self.k+1))
                        for length in {len(line) for line in self.lines}}
        self.neighbours = [tuple(rr*n+cc for rr in range(max(0,r-2),min(n,r+3))
                                   for cc in range(max(0,c-2),min(n,c+3)) if (rr,cc)!=(r,c))
                           for r in range(n) for c in range(n)]
        self.centre = [-(abs(2*r-n+1)+abs(2*c-n+1)) for r in range(n) for c in range(n)]
        self.bits = [1 << i for i in range(self.size)]
        self.cache = {}
        self.stats = {}
        self.deadline = float('inf')

    def _check(self):
        if time.perf_counter() >= self.deadline:
            raise _Timeout

    def _line(self, length, own, enemy):
        """Per-empty-cell potential; completion cells, not overlapping windows.

        fours[m] is the number of DISTINCT winning replies after playing m.
        threes[m] marks an extension that creates two distinct winning replies.
        One direction contributes at most one open-three, regardless of windows.
        """
        key = (length, own, enemy)
        found = self.cache.get(key)
        if found is not None:
            return found
        base = [0]*length
        four = [0]*length
        three = [0]*length
        win = [0]*length
        replies = [0]*length
        triples = []
        for mask in self.windows[length]:
            if mask & enemy:
                continue
            count = (mask & own).bit_count()
            empty = mask & ~own
            if not empty:
                continue
            ids = []
            bits = empty
            while bits:
                bit = bits & -bits
                ids.append(bit.bit_length()-1)
                bits -= bit
            # Low-order potential is subordinate to explicit tactical features.
            value = 0 if not count else max(1, int(120 * (0.12 ** (self.k-2-count))))
            value = min(value, 120)
            for m in ids:
                base[m] += value
            if count == self.k-1:
                win[ids[0]] = 1
            elif count == self.k-2:
                a,b = ids
                replies[a] |= 1 << b
                replies[b] |= 1 << a
            elif count == self.k-3:
                triples.append(ids)
        # For each possible first move, map each next extension to its distinct
        # completion cells. A pair of completions is a true open-four threat.
        extensions = {}
        for a,b,c in triples:
            for m,t,u in ((a,b,c),(a,c,b),(b,a,c),(b,c,a),(c,a,b),(c,b,a)):
                pairs = extensions.setdefault(m,{})
                pairs[t] = pairs.get(t,0) | (1 << u)
        for m in range(length):
            four[m] = min(2, replies[m].bit_count())
            if (own | enemy) & (1 << m):
                continue
            for t, completions in extensions.get(m,{}).items():
                if ((completions | replies[t]) & ~(1 << m)).bit_count() >= 2:
                    three[m] = 1
                    break
        result = tuple(zip(base, four, three, win))
        if len(self.cache) < self.MAX_LINE_CACHE:
            self.cache[key] = result
        return result

    @staticmethod
    def _score(feature):
        base, four, three, win = feature
        if win:
            return 10_000_000 + base
        if four >= 2:
            return 2_000_000 + base
        if four and three:
            return 200_000 + base
        if three >= 2:
            return 60_000 + base
        if four:
            return 18_000 + base
        if three:
            return 3_000 + base
        return base

    def _reset(self, board):
        self.board = [v for row in board for v in row]
        self.stones = [0, 0, 0]
        self.near = [0]*self.size
        self.features = [None, [[0]*4 for _ in range(self.size)], [[0]*4 for _ in range(self.size)]]
        self.scores = [None, [0]*self.size, [0]*self.size]
        self.win_cells = [None, set(), set()]
        self.line_bits = [[0, 0, 0] for _ in self.lines]
        self.infos = [[None, None, None] for _ in self.lines]
        self.empty = self.board.count(0)
        for cell, p in enumerate(self.board):
            if not p:
                continue
            self.stones[p] |= self.bits[cell]
            for q in self.neighbours[cell]:
                self.near[q] += 1
            for lid, bit in self.cell_lines[cell]:
                self.line_bits[lid][p] |= bit
        for lid, cells in enumerate(self.lines):
            bits = self.line_bits[lid]
            for p in (1,2):
                info = self._line(len(cells), bits[p], bits[3-p])
                self.infos[lid][p] = info
                for cell, delta in zip(cells, info):
                    f = self.features[p][cell]
                    for j in range(4):
                        f[j] += delta[j]
        self._refresh(range(self.size))
        self.tt = {}
        self.history = [None, [0]*self.size, [0]*self.size]
        self.killers = [[-1,-1] for _ in range(128)]

    def _refresh(self, cells):
        for p in (1,2):
            scores, features, wins = self.scores[p], self.features[p], self.win_cells[p]
            for cell in cells:
                scores[cell] = self._score(features[cell]) if not self.board[cell] else 0
                if not self.board[cell] and features[cell][3]:
                    wins.add(cell)
                else:
                    wins.discard(cell)

    def _replace_line(self, lid, p, info):
        old = self.infos[lid][p]
        self.infos[lid][p] = info
        features = self.features[p]
        for cell, before, after in zip(self.lines[lid], old, info):
            f = features[cell]
            f[0] += after[0]-before[0]
            f[1] += after[1]-before[1]
            f[2] += after[2]-before[2]
            f[3] += after[3]-before[3]

    def _push(self, cell, p):
        self.board[cell] = p
        self.stones[p] |= self.bits[cell]
        self.empty -= 1
        for q in self.neighbours[cell]:
            self.near[q] += 1
        saved, changed = [], {cell}
        for lid, bit in self.cell_lines[cell]:
            saved.append((lid, bit, self.infos[lid][1], self.infos[lid][2]))
            bits = self.line_bits[lid]
            bits[p] |= bit
            cells = self.lines[lid]
            changed.update(cells)
            for side in (1,2):
                self._replace_line(lid, side, self._line(len(cells),bits[side],bits[3-side]))
        self._refresh(changed)
        return saved, changed

    def _pop(self, cell, p, undo):
        saved, changed = undo
        self.board[cell] = 0
        self.stones[p] ^= self.bits[cell]
        self.empty += 1
        for q in self.neighbours[cell]:
            self.near[q] -= 1
        for lid, bit, first, second in saved:
            self.line_bits[lid][p] ^= bit
            self._replace_line(lid, 1, first)
            self._replace_line(lid, 2, second)
        self._refresh(changed)

    def _moves(self, p, ply=0, hint=-1, tactical=False):
        own, enemy = self.win_cells[p], self.win_cells[3-p]
        if own:
            return sorted(own), 'win'
        if enemy:
            return sorted(enemy), 'loss' if len(enemy)>1 else 'forced'
        a,b = self.scores[p], self.scores[3-p]
        moves = [m for m in range(self.size) if not self.board[m] and self.near[m]]
        if not moves:
            moves = [m for m in range(self.size) if not self.board[m]]
        forks = [m for m in moves if self.features[p][m][1]>=2]
        if forks:
            return sorted(forks,key=lambda m:(a[m],self.centre[m],-m),reverse=True), 'fork'
        if tactical:
            moves = [m for m in moves if self.features[p][m][1] or a[m]>=60_000 or b[m]>=60_000]
        # Tactical tiers precede TT/killer/history. Both attack and defence
        # contribute; tie-breaking is stable across hash/random seeds.
        hist = self.history[p]
        killers = self.killers[min(ply,127)]
        moves.sort(key=lambda m:(max(a[m],b[m])*4+a[m]+b[m],
                                 self.centre[m],-m),reverse=True)
        width = self.ROOT_WIDTH if ply==0 else self.WIDTH
        if tactical:
            width = min(width,8)
        moves=moves[:width]
        moves.sort(key=lambda m:(max(a[m],b[m])>=18_000, m==hint,
                                 max(a[m],b[m])*4+a[m]+b[m]+min(hist[m],500),
                                 m in killers,self.centre[m],-m),reverse=True)
        return moves, 'quiet'

    def _evaluate(self, p):
        # Side-to-move potential with modest tempo; tactical proofs are handled
        # separately. Magnitudes are kept far below the mate-score interval.
        totals=[]
        for side in (p,3-p):
            values=sorted((s for m,s in enumerate(self.scores[side]) if not self.board[m]),reverse=True)
            top=(values+[0,0,0])[:3]
            totals.append(top[0]+top[1]//4+top[2]//8+sum(values)//32)
        return (totals[0]*11)//10-totals[1]

    def _vcf(self, p, remaining, failed):
        """Find a verified continuous-four win; None means NOT proven.

        Every attack must leave a check (an immediate winning completion), so
        the defender's response is uniquely forced. Two different completions
        prove a win. Defender counter-wins are checked before forcing a block.
        No conclusion about loss is drawn from failure of this selective search.
        """
        self._check()
        self.stats['vcf_nodes'] += 1
        if self.win_cells[p]:
            return (min(self.win_cells[p]),)
        if remaining<=0 or len(self.win_cells[3-p])>1:
            return None
        key=(self.stones[1],self.stones[2])
        if failed.get(key,-1)>=remaining:
            return None
        if self.win_cells[3-p]:
            moves=list(self.win_cells[3-p])
        else:
            moves=[m for m in range(self.size) if not self.board[m] and self.features[p][m][1]]
        moves.sort(key=lambda m:(self.scores[p][m],self.scores[3-p][m],-m),reverse=True)
        for move in moves:
            undo=self._push(move,p)
            try:
                if self.win_cells[3-p]:
                    continue
                wins=self.win_cells[p]
                if len(wins)>1:
                    return (move,)
                if not wins:
                    continue
                block=next(iter(wins))
                reply=self._push(block,3-p)
                try:
                    tail=self._vcf(p,remaining-1,failed)
                    if tail is not None:
                        return (move,block)+tail
                finally:
                    self._pop(block,3-p,reply)
            finally:
                self._pop(move,p,undo)
        failed[key]=remaining
        return None

    @staticmethod
    def _pack(value, ply):
        return value+ply if value>MATE//2 else value-ply if value < -MATE//2 else value

    @staticmethod
    def _unpack(value, ply):
        return value-ply if value>MATE//2 else value+ply if value < -MATE//2 else value

    def _search(self, depth, alpha, beta, p, ply, qleft):
        self.stats['nodes'] += 1
        self._check()
        if not self.empty:
            return 0, -1
        key = (self.stones[1],self.stones[2],p)
        hint = -1
        alpha0 = alpha
        if self.USE_TT and depth>0:
            entry = self.tt.get(key)
            if entry is not None:
                ed,ev,flag,hint = entry
                self.stats['tt_hits'] += 1
                if ed>=depth:
                    value = self._unpack(ev,ply)
                    if flag==0 or flag==1 and value>=beta or flag==-1 and value<=alpha:
                        self.stats['tt_cutoffs'] += 1
                        return value,hint
        moves, kind = self._moves(p,ply,hint,depth<=0)
        if kind=='win':
            return MATE-ply-1,moves[0]
        if kind=='loss':
            return -MATE+ply+2,moves[0]
        if kind=='fork':
            return MATE-ply-3,moves[0]
        if depth<=0:
            self.stats['qnodes'] += 1
            stand = self._evaluate(p)
            if qleft<=0:
                return stand,moves[0] if moves else -1
            dangerous = kind=='forced' or max(self.scores[3-p],default=0)>=60_000
            if not dangerous:
                if stand>=beta:
                    return stand,-1
                alpha=max(alpha,stand)
            best = -INF if dangerous else stand
        else:
            best = -INF
        if not moves:
            return self._evaluate(p),-1
        bestmove=moves[0]
        for index,m in enumerate(moves):
            reduced=(self.USE_LMR and depth>=3 and index>=4 and kind=='quiet'
                     and self.scores[p][m]<18_000 and self.scores[3-p][m]<18_000)
            undo = self._push(m,p)
            try:
                nextdepth=depth-1
                nextq=qleft-1 if depth<=0 else qleft
                if self.USE_PVS and depth>1 and index>0:
                    value=-self._search(nextdepth-int(reduced),-alpha-1,-alpha,3-p,ply+1,nextq)[0]
                    if reduced:
                        self.stats['lmr_reductions'] += 1
                    if reduced and value>alpha:
                        self.stats['lmr_researches'] += 1
                        value=-self._search(nextdepth,-alpha-1,-alpha,3-p,ply+1,nextq)[0]
                    if alpha<value<beta:
                        self.stats['pvs_researches'] += 1
                        value=-self._search(nextdepth,-beta,-alpha,3-p,ply+1,nextq)[0]
                else:
                    value=-self._search(nextdepth,-beta,-alpha,3-p,ply+1,nextq)[0]
            finally:
                self._pop(m,p,undo)
            if value>best:
                best,bestmove=value,m
            alpha=max(alpha,value)
            if alpha>=beta:
                self.stats['cutoffs'] += 1
                self.history[p][m] += max(1,depth)**2
                killers=self.killers[min(ply,127)]
                if killers[0]!=m:
                    killers[1],killers[0]=killers[0],m
                break
        if self.USE_TT and depth>0 and (key in self.tt or len(self.tt)<self.MAX_TT):
            flag = -1 if best<=alpha0 else 1 if best>=beta else 0
            self.tt[key]=(depth,self._pack(best,ply),flag,bestmove)
        return best,bestmove

    def get_move(self, board, last_opponent_move, time_limit):
        start=time.perf_counter()
        self.deadline=start+max(0.0,float(time_limit))*self.TIME_FRACTION
        self.stats=dict(nodes=0,qnodes=0,tt_hits=0,tt_cutoffs=0,pvs_researches=0,
                        cutoffs=0,completed_depth=0,timed_out=False,score=0,
                        vcf_nodes=0,lmr_reductions=0,lmr_researches=0)
        empties=[r*self.n+c for r in range(self.n) for c in range(self.n) if not board[r][c]]
        if not empties:
            return (0,0)
        best=max(empties,key=lambda m:(self.centre[m],-m))
        if len(empties)==self.size:
            return divmod(best,self.n)
        # The cache is bounded and reused within a game; reset before overflow
        # rather than evicting on every search node.
        if len(self.cache)>self.MAX_LINE_CACHE*0.8:
            self.cache.clear()
        self._reset(board)
        moves,kind=self._moves(self.player_id)
        if moves:
            best=moves[0]
        if kind in ('win','loss','fork','forced'):
            self.stats['stop_reason']=kind
            return divmod(best,self.n)
        deadline=self.deadline
        self.deadline=min(deadline,start+max(0.0,float(time_limit))*self.VCF_FRACTION)
        try:
            proof=self._vcf(self.player_id,self.VCF_DEPTH,{})
            if proof:
                self.stats['stop_reason']='vcf_proof'
                self.stats['vcf_line']=[divmod(m,self.n) for m in proof]
                return divmod(proof[0],self.n)
        except _Timeout:
            pass
        finally:
            self.deadline=deadline
        try:
            for depth in range(1,self.MAX_DEPTH+1):
                value,move=self._search(depth,-INF,INF,self.player_id,0,self.QDEPTH)
                if move>=0:
                    best=move
                self.stats['completed_depth']=depth
                self.stats['score']=value
                if abs(value)>MATE//2:
                    break
                self._check()
        except _Timeout:
            self.stats['timed_out']=True
        self.stats['tt_entries']=len(self.tt)
        self.stats['line_cache_entries']=len(self.cache)
        self.stats['elapsed']=time.perf_counter()-start
        return divmod(best,self.n)
