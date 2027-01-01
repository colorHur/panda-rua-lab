"""Write the README figure to stdout from the validated public counts."""
from html import escape
from report import END, load, validate


def render(data):
    panels = validate(data)["panels"]
    colors = ("#00796e", "#d86b32", "#b8c9d4")
    ink = "#102f3b"
    muted = "#415f6b"
    xcols = (782, 888, 988)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 512" '
           'width="1060" height="512" role="img" aria-labelledby="title desc">',
           '<title id="title">推理时限和完工预算的两次配对实验</title>',
           '<desc id="desc">按时、迟到和求助的数量。每次实验各有 72 个故障起点，两批独立。</desc>',
           '<rect width="1060" height="512" rx="20" fill="#f5f9fa"/>',
           '<g font-family="Arial, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def text(x, y, value, size=20, weight=400, fill=ink, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def rectangle(x, y, width, height, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')

    text(34,44,"PANDA   /   移动托盘分拣",19,700,"#00796e")
    text(34,77,"每组 72 个故障起点，组内配对比较",21,500,muted)
    for x, label, color in zip(xcols, ("按时","迟到","求助"), colors):
        rectangle(x-38,57,15,15,color)
        text(x+7,72,label,19,600,muted,"middle")

    def row(y, label, values, n):
        text(36,y+7,label,20,500)
        start = 262
        for key, color, col in zip(END, colors, xcols):
            width = 432 * values[key] // n
            if width:
                rectangle(start,y-12,width,24,color)
            start += width
            text(col,y+8,values[key],24,700,ink,"middle")

    a, b = panels["speed"], panels["finish"]
    first, second = a["arms"]["fresh"], a["arms"]["graph"]
    text(34,134,"01    缩短提案延迟",24,700)
    row(177,f'常规推理   {first["p50_ms"]:.2f} ms',first,a["orders"])
    row(220,f'计算图       {second["p50_ms"]:.2f} ms',second,a["orders"])
    moved = a["transitions"][0]["counts"][2][1]
    text(35,265,f'模型提案的中位延迟缩短，{moved} 单从求助变为迟到。两组按时交付的起点相同。',19,400,muted)
    rectangle(34,290,992,1,"#c5d6dc")
    text(34,333,"02    增加完工时间检查",24,700)
    text(328,332,"另取一批新起点",18,400,muted)
    row(375,"计算图",b["arms"]["graph"],b["orders"])
    row(418,"计算图 + 完工预测",b["arms"]["estimate"],b["orders"])
    matrix = b["transitions"][0]["counts"]
    text(35,469,f'{matrix[1][2]} 单从迟到变为求助，另有 {matrix[0][2]} 单原本能按时完成，却被提前放弃。',19,400,muted)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    print(render(load()), end="")
