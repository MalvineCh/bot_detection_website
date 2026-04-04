@router.post("/analyze/profile", response_model=ProfileAnalyzeResponse, status_code=status.HTTP_201_CREATED)
def analyze_profile(...) -> ProfileAnalyzeResponse:
    try:
        return service.analyze_profile(db, payload.profile_url)
    except IncompleteInputDataError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FeatureCompatibilityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ModelArtifactNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except PredictionExecutionError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
