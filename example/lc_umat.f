C======================================================================
C  LC_UMAT.F  Lemaitre-Chaboche model for Abaqus/Standard: 316H
C  stainless steel at 550 C, two Armstrong-Frederick backstresses and
C  Voce isotropic hardening. Same constants, return map and consistent
C  tangent as lc_3d.py, which describes the formulation.
C
C  Voigt order 11, 22, 33, 12, 13, 23. Stress and backstresses hold
C  tensor shears; strain holds engineering shears, as Abaqus passes it.
C  Small strain only: the backstresses are not rotated (NLGEOM=NO).
C
C  STATEV: 1..6 chi_1; 7..12 chi_2; 13 R; 14 p; 15..50 DDSDDE, row by
C  row.
C
C  Input deck:
C      *DEPVAR
C      50
C      *USER MATERIAL, CONSTANTS=0
C      *STEP, UNSYMM=YES        (DDSDDE is not symmetric)
C======================================================================
      SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),DFGRD1(3,3)
C
      REAL*8 MU, NU, NVEC(6)
      REAL*8 CEL(6,6), SIGTR(6), STR(6), XITR(6), XIHAT(6)
      REAL*8 CHI1(6), CHI2(6), ZVEC(6), ZHAT(6), DEL(6), DDOTLC
      INTEGER I, J, ITER, MAXIT
      PARAMETER (E = 158000.0D0, NU = 0.3D0, SIGY = 98.8D0,
     1 CK1 = 64341.0D0, CK2 = 5227.0D0, GK1 = 1410.85D0,
     2 GK2 = 47.19D0, QB = 142.7D0, BB = 6.9D0)
      PARAMETER (TOL = 1.0D-8, MAXIT = 1000, BIG = 1.0D30)
      DATA DEL /3*1.0D0, 3*0.0D0/
C
      IF (NTENS .NE. 6 .OR. NSTATV .LT. 50) THEN
          WRITE(7,*) 'LC_UMAT ERROR: NTENS =', NTENS, ', NSTATV =',
     1     NSTATV, '; needs 3D elements and *DEPVAR 50'
          CALL XIT
      END IF
C
      MU   = E/(2.0D0*(1.0D0 + NU))
      BULK = E/(3.0D0*(1.0D0 - 2.0D0*NU))
      XLAM = E*NU/((1.0D0 + NU)*(1.0D0 - 2.0D0*NU))
      DO J = 1, 6
          DO I = 1, 6
              CEL(I,J) = 0.0D0
          END DO
      END DO
      DO I = 1, 3
          DO J = 1, 3
              CEL(I,J) = XLAM
          END DO
          CEL(I,I) = XLAM + 2.0D0*MU
          CEL(I+3,I+3) = MU
      END DO
C
C     Elastic trial state
      DO I = 1, 6
          CHI1(I) = STATEV(I)
          CHI2(I) = STATEV(6+I)
          SIGTR(I) = STRESS(I)
          DO J = 1, 6
              SIGTR(I) = SIGTR(I) + CEL(I,J)*DSTRAN(J)
          END DO
      END DO
      RN = STATEV(13)
      PN = STATEV(14)
      PRESS = (SIGTR(1) + SIGTR(2) + SIGTR(3))/3.0D0
      DO I = 1, 6
          STR(I) = SIGTR(I) - PRESS*DEL(I)
          XITR(I) = STR(I) - (CHI1(I) + CHI2(I))
      END DO
      FTR = SQRT(1.5D0*DDOTLC(XITR, XITR)) - (SIGY + RN)
C
      IF (FTR .LE. TOL) THEN
          DO J = 1, 6
              STRESS(J) = SIGTR(J)
              DO I = 1, 6
                  DDSDDE(I,J) = CEL(I,J)
              END DO
          END DO
          GOTO 200
      END IF
C
C     Safeguarded Newton on G(DL) = mises(XIHAT) - A*DL - (SIGY + R).
C     G(0) = FTR > 0, so DLLO (where G > 0) starts at 0 and DLHI is the
C     smallest DL found with G < 0. A Newton step that leaves
C     (DLLO, DLHI) is replaced by bisection, or by doubling while no
C     DLHI is known.
      DL   = FTR/(3.0D0*MU + CK1 + CK2)
      DLLO = 0.0D0
      DLHI = BIG
      DO ITER = 1, MAXIT
          D1 = 1.0D0 + GK1*DL
          D2 = 1.0D0 + GK2*DL
          DR = 1.0D0 + BB*DL
          DO I = 1, 6
              XIHAT(I) = STR(I) - CHI1(I)/D1 - CHI2(I)/D2
              ZVEC(I) = CHI1(I)*(GK1/D1**2) + CHI2(I)*(GK2/D2**2)
          END DO
          QVM = SQRT(1.5D0*DDOTLC(XIHAT, XIHAT))
          DO I = 1, 6
              NVEC(I) = XIHAT(I)/QVM
          END DO
          RCUR = (RN + BB*QB*DL)/DR
          RES = QVM - (3.0D0*MU + CK1/D1 + CK2/D2)*DL - (SIGY + RCUR)
          XKEFF = 3.0D0*MU + CK1/D1**2 + CK2/D2**2
     1     + BB*(QB - RN)/DR**2 - 1.5D0*DDOTLC(NVEC, ZVEC)
          IF (ABS(RES) .LT. TOL) GOTO 100
C
          IF (RES .GT. 0.0D0) THEN
              DLLO = MAX(DLLO, DL)
          ELSE
              DLHI = MIN(DLHI, DL)
          END IF
          IF (XKEFF .GT. 0.0D0) THEN
              CAND = DL + RES/XKEFF
          ELSE IF (RES .GT. 0.0D0) THEN
              CAND = BIG
          ELSE
              CAND = 0.5D0*(DLLO + DL)
          END IF
          IF (CAND .LE. DLLO .OR. CAND .GE. DLHI) THEN
              IF (DLHI .LT. BIG) THEN
                  CAND = 0.5D0*(DLLO + DLHI)
              ELSE
                  CAND = 2.0D0*MAX(DL, 1.0D-16)
              END IF
          END IF
          DL = MAX(CAND, 0.0D0)
      END DO
C     Not converged: ask Abaqus for a smaller increment.
      PNEWDT = 0.25D0
      RETURN
C
  100 CONTINUE
      DO I = 1, 6
          STRESS(I) = SIGTR(I) - 3.0D0*MU*DL*NVEC(I)
          STATEV(I) = (CHI1(I) + CK1*DL*NVEC(I))/D1
          STATEV(6+I) = (CHI2(I) + CK2*DL*NVEC(I))/D2
      END DO
      STATEV(13) = RCUR
      STATEV(14) = PN + DL
C
C     Consistent tangent
C       K d x d + THETA 2mu I_dev + 9mu^2 BETA N x N - FACZ ZHAT x N.
C     The last term makes it non-symmetric.
      THETA = 1.0D0 - 3.0D0*MU*DL/QVM
      BETA  = DL/QVM - 1.0D0/XKEFF
      XNZ   = DDOTLC(NVEC, ZVEC)
      FACZ  = 9.0D0*MU**2*DL/(QVM*XKEFF)
      DO I = 1, 6
          ZHAT(I) = ZVEC(I) - 1.5D0*XNZ*NVEC(I)
      END DO
      DO J = 1, 6
          DO I = 1, 6
              DDSDDE(I,J) = BULK*DEL(I)*DEL(J)
     1         + 9.0D0*MU**2*BETA*NVEC(I)*NVEC(J)
     2         - FACZ*ZHAT(I)*NVEC(J)
          END DO
      END DO
      DO J = 1, 3
          DO I = 1, 3
              IF (I .EQ. J) THEN
                  DDSDDE(I,J) = DDSDDE(I,J)
     1             + THETA*2.0D0*MU*(2.0D0/3.0D0)
              ELSE
                  DDSDDE(I,J) = DDSDDE(I,J)
     1             + THETA*2.0D0*MU*(-1.0D0/3.0D0)
              END IF
          END DO
          DDSDDE(J+3,J+3) = DDSDDE(J+3,J+3) + THETA*MU
      END DO
C
  200 CONTINUE
      DO I = 1, 6
          DO J = 1, 6
              STATEV(14 + (I-1)*6 + J) = DDSDDE(I,J)
          END DO
      END DO
      RETURN
      END
C
C     a:b for Voigt vectors holding tensor shear components
      REAL*8 FUNCTION DDOTLC(A, B)
      INCLUDE 'ABA_PARAM.INC'
      DIMENSION A(6), B(6)
      DDOTLC = A(1)*B(1) + A(2)*B(2) + A(3)*B(3)
     1 + 2.0D0*(A(4)*B(4) + A(5)*B(5) + A(6)*B(6))
      RETURN
      END
