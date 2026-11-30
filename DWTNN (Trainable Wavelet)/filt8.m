function [Lo_D,Hi_D,Lo_R,Hi_R] = genfilt8(t0,t1,t2)    
% length 8 orthogonal scaling filter as a function of 3 angles.
% Ivan Selesnick, 1997
    L=8; 
    h=zeros(1,L);    
    g=zeros(1,L);

    t3 = 1/4*pi-t0-t1-t2;
    h(1) = cos(t3)*cos(t2)*cos(t1)*cos(t0);
    h(2) = cos(t3)*cos(t2)*cos(t1)*sin(t0);
    h(3) = -cos(t3)*cos(t2)*sin(t1)*sin(t0)-cos(t3)*sin(t2)*sin(t1)*cos(t0)-...
                    sin(t3)*sin(t2)*cos(t1)*cos(t0);
    h(4) = cos(t3)*cos(t2)*sin(t1)*cos(t0)-cos(t3)*sin(t2)*sin(t1)*sin(t0)-...
                    sin(t3)*sin(t2)*cos(t1)*sin(t0);
    h(5) = -cos(t3)*sin(t2)*cos(t1)*sin(t0)+sin(t3)*sin(t2)*sin(t1)*sin(t0)-...
                    sin(t3)*cos(t2)*sin(t1)*cos(t0);
    h(6) = cos(t3)*sin(t2)*cos(t1)*cos(t0)-sin(t3)*sin(t2)*sin(t1)*cos(t0)-...
                    sin(t3)*cos(t2)*sin(t1)*sin(t0);
    h(7) = -sin(t3)*cos(t2)*cos(t1)*sin(t0);
    h(8) = sin(t3)*cos(t2)*cos(t1)*cos(t0);

    %Computing the coefficients of the wavelet filter 'g'.
    for n=0:1:L-1
        g(n+1)=(-1)^n * h(L-n);
    end
    
    Lo_R=h;
    Hi_R=g;
    Lo_D=h(end:-1:1);
    Hi_D=g(end:-1:1);    
end






