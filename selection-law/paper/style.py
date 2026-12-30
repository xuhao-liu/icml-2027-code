plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'legend.frameon':False,'lines.linewidth':1.2})
C=dict(law='#0b5fa5',bound='#7fb2d9',slope='#d1711e',gauss='#5a9a57',gpd='#8a63a8')
def save(f,n): f.savefig(f'{H}/fig/{n}.pdf',bbox_inches='tight',pad_inches=.02); f.savefig(f'{H}/fig/{n}.png',dpi=130,bbox_inches='tight'); plt.close(f)
