"""题面展示层：原生 MathML 离线排版，不参与抽题、标准答案或判分。"""
from html import escape


def tag(name, body, **attrs):
    attributes = ''.join(f' {k}="{escape(str(v), quote=True)}"' for k, v in attrs.items())
    return f'<{name}{attributes}>{body}</{name}>'


def mi(x): return tag('mi', escape(str(x)))
def mn(x): return tag('mn', escape(str(x)))
def mo(x): return tag('mo', escape(str(x)))
def mt(x): return tag('mtext', escape(str(x)))
def row(*x): return tag('mrow', ''.join(x))
def sub(a, b): return tag('msub', a+b)
def sup(a, b): return tag('msup', a+b)
def frac(a, b): return tag('mfrac', a+b)
def par(a): return row(mo('('), a, mo(')'))
def comma(*xs): return mo(',').join(xs)
def eq(a, b): return row(a, mo('='), b)
def fn(name, argument): return row(tag('mi', escape(name), mathvariant='normal'), par(argument))
def hat(x): return tag('mover', mi(x)+mo('^'), accent='true')
def prime(x): return sup(mi(x), mo('′'))
def math(x): return tag('math', row(x), xmlns='http://www.w3.org/1998/Math/MathML')
def p(text): return f'<p>{text}</p>'
def block(label, x): return f'<div class="math-block"><span class="math-caption">{escape(label)}</span>{math(x)}</div>'
def derivative(y, x): return frac(row(mo('∂'), y), row(mo('∂'), x))
def val(state): return fn('V', mi(state))
def qval(state, action): return fn('Q', comma(mi(state), mt(action)))


def statement_html(s):
    d=s.get('display_data', {}); key=s['id']
    if key=='slA': return p(escape(s['text']))
    if key=='slB':
        prediction=eq(hat('y'), row(mi('b'),mo('+'),mi('w'),mi('x')))
        initial=comma(eq(par(comma(mi('b'),mi('w'))),par(comma(mn(d['bias']),mn(d['w'])))),eq(mi('η'),mn(d['eta'])),eq(mi('m'),mn(2)))
        residual=row(sub(hat('y'),mi('i')),mo('−'),sub(mi('y'),mi('i')))
        loss=eq(mi('L'),row(frac(mn(1),row(mn(2),mi('m'))),tag('munderover',mo('∑')+eq(mi('i'),mn(1))+mi('m')),sup(par(residual),mn(2))))
        regularized=comma(eq(mi('J'),row(mi('L'),mo('+'),frac(mi('λ'),mn(2)),sup(mi('w'),mn(2)))),eq(mi('λ'),mn(d['lam'])))
        return block('线性模型',prediction)+block('初值与学习率',initial)+block('平方损失',loss)+block('L2 正则化',regularized)+p('不正则化偏置 '+math(mi('b'))+'，因此两种更新的偏置相同。后两项考察多维权重的一般 L1/L2 性质，不要求额外计算。无正则与有正则两次更新均从上述同一初值出发，分别计算，不连续更新。')
    if key=='slC':
        return block('基函数与输入',comma(eq(fn('φ',mi('x')),sup(par(comma(mn(1),mi('x'),sup(mi('x'),mn(2)))),mi('T'))),eq(mi('x'),mn(d['x']))))+block('系数与预测',comma(eq(mi('θ'),sup(par(comma(*(mn(v) for v in d['coeff']))),mi('T'))),eq(hat('y'),row(sup(mi('θ'),mi('T')),fn('φ',mi('x'))))))+p('下表三个候选模型在同一训练 / 验证划分上评估；按验证误差选模型。')
    if key=='slD':
        aj=sub(mi('a'),mi('j'));pj=sub(mi('p'),mi('j'));yj=sub(mi('y'),mi('j'))
        denom=row(tag('munderover',mo('∑')+eq(mi('k'),mn(1))+mn(3)),fn('exp',sub(mi('a'),mi('k'))))
        return block('三类 logits',eq(par(comma(*(sub(mi('a'),mn(i)) for i in [1,2,3]))),par(comma(row(tag('mi','ln',mathvariant='normal'),mn(d['k'])),mn(0),mn(0)))))+p(f'正确类别为 <strong>{d["target"]}</strong>。令 '+math(sub(mi('y'),mi('j')))+' 为 one-hot 标签分量，'+math(sub(mi('p'),mt('正确类别')))+' 为正确类别的预测概率。')+block('Softmax',eq(pj,frac(fn('exp',aj),denom)))+block('单样本交叉熵',eq(mi('L'),row(mo('−'),tag('mi','ln',mathvariant='normal'),sub(mi('p'),mt('正确类别')))))+block('给定梯度',comma(eq(derivative(mi('L'),aj),row(pj,mo('−'),yj)),eq(mi('η'),mn(d['eta']))))+p('直接对 logits 做一步梯度下降；这里没有正则项。')
    if key.startswith('rl'):
        conditions=block('折扣与学习率',comma(eq(mi('γ'),mn(d['gamma'])),eq(mi('α'),mn(d['alpha']))))
        old=block('给定旧值',comma(*(eq(val(state),mn(d['v'+state.lower()])) for state in ['A','B','C']),eq(val('T'),mn(0))))
        trajectory='<div class="sample-path" aria-label="观测轨迹">'+''.join([
            '<span class="path-state">A</span>',f'<span class="path-edge"><span>左 · r₁ = {d["ra"]}</span><span aria-hidden="true">⟶</span></span>',
            '<span class="path-state">B</span>',f'<span class="path-edge"><span>结束 · r₂ = {d["rb"]}</span><span aria-hidden="true">⟶</span></span>',
            '<span class="path-state terminal">T</span>'])+'</div>'
        common=conditions+old+trajectory
        if key=='rlA':
            index=row(mi('t'),mo('+'),mi('k'),mo('+'),mn(1))
            ret=eq(sub(mi('G'),mi('t')),row(tag('munderover',mo('∑')+eq(mi('k'),mn(0))+mo('∞')),sup(mi('γ'),mi('k')),sub(mi('r'),index)))
            return p('T 为终止状态，终止后的奖励与价值均为 0。固定策略在 A、B 各自的两个动作间均匀选择。')+common+block('回报定义',ret)+p('下面各小题均从给定旧值独立计算，不把其他小题的更新结果代入。')
        shared=p('沿用 <a href="#rlA" class="anchor">2A 的 MDP 与观测轨迹</a>。本小题仍从给定旧值独立计算。')+common
        if key=='rlB':
            return shared+p(f'first-visit MC 以前已对 A 记录 {d["count"]} 个回报，平均值为 {d["va"]}；加入本轨迹后重新求平均。TD(0) 只使用本轨迹的第一条转移。')
        if key=='rlC':
            return shared+block('给定旧 Q 表',comma(eq(qval('A','左'),mn(d['q0'])),eq(qval('B','结束'),mn(d['qfinish'])),eq(qval('B','另一动作'),mn(d['qother']))))+p('实际轨迹下一步选择了“结束”，但本问采用 Q-learning。')
        policy=lambda action:row(mi('π'),par(row(mt(action),mo('|'),mi('B'),mo(';'),mi('θ'))))
        den=row(fn('exp',mi('θ')),mo('+'),mn(1))
        grad=derivative(row(tag('mi','log',mathvariant='normal'),mi('π')),mi('θ'))
        update=eq(prime('θ'),row(mi('θ'),mo('+'),mi('α'),mo('·'),sup(mi('γ'),mi('t')),mo('·'),sub(mi('G'),mi('t')),mo('·'),grad))
        return shared+p('先辨析 DQN 的经验回放与固定目标网络作用；参数更新部分另使用 B 上的策略：')+block('动作“结束”',eq(policy('结束'),frac(fn('exp',mi('θ')),den)))+block('另一动作',eq(policy('另一动作'),frac(mn(1),den)))+p('初始 '+math(eq(mi('θ'),mn(0)))+'。在 '+math(eq(mi('t'),mn(1)))+' 采样到“结束”，给定旧参数处 '+math(eq(grad,mn(.5)))+'。')+block('策略梯度更新',update)+p('只做这一时刻的更新。')
    return p(escape(s['text']))


def label_html(field):
    key=field['id'];label=escape(field['label'])
    if key=='rlD.probability':
        return '更新后 '+math(row(mi('π'),par(row(mt('结束'),mo('|'),mi('B'),mo(';'),prime('θ')))))
    for plain,expression in [('Q(A,左)',qval('A','左')),('Q(B,结束)',qval('B','结束')),('V(B)',val('B'))]:
        if plain in field['label']:
            a,b=field['label'].split(plain,1)
            return escape(a)+math(expression)+escape(b)
    if key in ['slB.gb','slB.gw','slB.rgb','slB.rgw']:
        return math(derivative(mi('J' if '.r' in key else 'L'),mi('b' if key.endswith('b') else 'w')))
    for plain,expression in [('ŷ',hat('y')),('b′',prime('b')),('w′',prime('w')),('G₀',sub(mi('G'),mn(0))),('G₁',sub(mi('G'),mn(1))),('θ′',prime('θ')),('φ',mi('φ')),('θ',mi('θ'))]:
        if plain in field['label']:
            a,b=field['label'].split(plain,1)
            return escape(a)+math(expression)+escape(b)
    return label
