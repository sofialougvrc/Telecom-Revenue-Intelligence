import pandas as pd,numpy as np
from html import escape
def show_table(frame,title,expanded=False):
    # Full rows retained in a collapsible inline output, not an external file.
    opening=' open' if expanded else ''
    display(HTML('<details'+opening+'><summary><b>'+escape(title)+f'</b> — {len(frame):,} rows × {len(frame.columns)} columns</summary><div style="max-height:650px;overflow:auto">'+frame.to_html(index=False,escape=True,float_format=lambda x:f'{x:,.8g}')+'</div></details>'))
def show_stage(folder,title):
    for p in sorted((Path(folder)/'tables').glob('*.csv')):
        try:show_table(pd.read_csv(p),title+' / '+p.stem)
        except pd.errors.EmptyDataError:pass
    for p in sorted((Path(folder)/'figures').glob('*.png')):
        display(Markdown('**'+title+' — '+p.stem.replace('_',' ')+'**'));display(Image(filename=str(p),width=1000))

