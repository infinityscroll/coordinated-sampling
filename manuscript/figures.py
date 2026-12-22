"""Vector figures. Build with ReportLab; no user data or model scores needed."""
from math import comb
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

ink,slate,green,orange,graph,mute=['#172B37','#465F6B','#02776D','#AA421F','#CCDBDC','#F2F6F6']
def begin(name,height):
    global c
    c=Canvas(name+'.pdf',pagesize=(450,height),invariant=True)
    c.setAuthor('')
    c.setTitle('Coordinated sampling')
    c.setLineJoin(1)
    c.setLineCap(1)

def end():
    c.showPage()
    c.save()


def label(x,y,t,size=8,color=slate,bold=False,align='left'):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    method={'left':c.drawString,'right':c.drawRightString,'middle':c.drawCentredString}
    method[align](x,y,t)


def line(x,y,x2,y2,color=graph,size=.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(size)
    c.line(x,y,x2,y2)


def path(points,color,width=1.6):
    p=c.beginPath()
    p.moveTo(*points[0])
    for pt in points[1:]:p.lineTo(*pt)
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.drawPath(p,fill=0,stroke=1)


def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.circle(x,y,r,stroke=0,fill=1)


def minimax(k,b):
    a=b*k
    v=[[0.]*(k+1) for _ in range(k+1)]
    for j in range(1,k+1):
        for i in range(1,k+1):
            v[j][i]=(1 + a*v[j-1][i-1]+(k-a)*(v[j][i-1]+v[j-1][i]))/(2*k-a)
    return v[k][k]


def curves():
    begin('frontier',148)
    x=lambda a:28+a*240
    y=lambda a:28+(a-.5)*194
    for val in (.5,.6,.7,.8,.9,1.):
        line(28,y(val),268,y(val))
        label(22,y(val)-2.5,f'{val:.1f}',7.8,align='right')
    for val in (0,.25,.5,.75,1.):
        label(x(val),15,f'{val:.0%}',7.7,align='middle')
    for j,(k,co) in enumerate([(1,slate),(4,orange),(16,green)]):
        pts=[(x(i/160),y(minimax(k,i/160))) for i in range(161)]
        path(pts,co,1.65)
        dot(*pts[0],2.1,co)
        value=1-comb(2*k,k)/4**k
        assert abs(value-minimax(k,0))<1e-11
        n=2-j
        row=106-26*n
        line(300,row,315,row,co,1.9)
        label(323,row-2.6,f'{k} draw'+('s' if k>1 else ''),8.8,ink,True)
        label(438,row-2.6,f'{value:.2%}',9,co,True,align='right')
    label(7,137,'Fraction of the central optimum guaranteed',9,ink,True)
    label(300,137,'As overlap tends to zero',9,ink,True)
    line(300,124.5,439,124.5)
    line(300,35.5,439,35.5)
    label(148,1.5,'Overlap of the two probability distributions',8.2,slate,False,'middle')
    label(300,21,'Both devices take the same',8.2)
    label(300,9,'number of draws in each curve.',8.2)
    end()


def clocks():
    begin('clock-order',123)
    # Two identical-weight labels with first unit times 0.23 and 0.59.
    # t is in unit-rate time (not rescaled by the common weight).
    def inverse(x,m):
        import math
        a,b=0.,30.
        for _ in range(90):
            t=(a+b)*.5
            g=t-math.log(sum(t**h/math.factorial(h) for h in range(m)))
            if g>x:b=t
            else:a=t
        return b
    pts=[]
    for idx,e in enumerate([.23,.59]):
        for m in range(1,5):pts.append((inverse(e,m),idx,m))
    pts.sort()
    xx=lambda x:75+102*x
    endp=xx((pts[2][0]+pts[3][0])/2)
    c.setFillColor(HexColor('#E0F1ED'))
    c.rect(75,33,endp-75,60,stroke=0,fill=1)
    for idx,who in enumerate(['Label A','Label B']):
        y=78-30*idx
        label(6,y-3,who,9,ink,True)
        line(75,y,435,y,slate,.5)
    for i,(t,idx,m) in enumerate(pts):
        if xx(t)>433:continue
        co=(green if idx==0 else orange) if i<3 else '#99ACB3'
        dot(xx(t),78-30*idx,3.4,co)
        label(xx(t),87 if idx==0 else 34,str(m),8,co,True,'middle')
    line(endp,26,endp,96,green,1)
    label(6,107,'One clock per label',9.6,ink,True)
    label(435,107,'A shared quantile fixes the later times',8.8,slate,False,'right')
    label(6,7,'First three arrivals',8.4,slate)
    label(95,7,' '.join('AB'[x[1]] for x in pts[:3]),8.8,green,True)
    label(221,7,'Uniformly shuffled',8.4,slate)
    label(435,7,'AAB, ABA or BAA',8.8,ink,True,'right')
    end()
if __name__=='__main__':
    curves()
    clocks()
