"""Source-matched detail metrics. Sharpness alone would reward noise."""
import torch
import torch.nn.functional as F


def detail_gradient_loss(image,target,alpha):
    core=(alpha>.9).float().permute(0,3,1,2)
    core=-F.max_pool2d(-core,5,1,2);core=core.permute(0,2,3,1)
    total=image.new_zeros(())
    for axis in (1,2):
        a,b=[slice(None)]*4,[slice(None)]*4;a[axis]=slice(1,None);b[axis]=slice(None,-1)
        weights=core[tuple(a)]*core[tuple(b)]
        error=((image[tuple(a)]-image[tuple(b)])-(target[tuple(a)]-target[tuple(b)])).abs()
        total+=(error*weights).sum()/(3*weights.sum().clamp_min(1))
    return total/2


@torch.no_grad()
def foreground_ssim(image,target,alpha):
    x=image.permute(0,3,1,2);y=target.permute(0,3,1,2)
    mx=F.avg_pool2d(x,7,1,3);my=F.avg_pool2d(y,7,1,3)
    vx=F.avg_pool2d(x*x,7,1,3)-mx*mx;vy=F.avg_pool2d(y*y,7,1,3)-my*my
    xy=F.avg_pool2d(x*y,7,1,3)-mx*my
    score=((2*mx*my+.01**2)*(2*xy+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    weight=alpha.permute(0,3,1,2)
    return (score*weight).sum()/(3*weight.sum().clamp_min(1))
