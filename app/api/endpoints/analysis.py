from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_analysis_service, get_db, require_role
from app.db.models import User
from app.db.repositories import AnalysisRepository
from app.ml.predict import (
    FeatureCompatibilityError,
    IncompleteInputDataError,
    ModelArtifactNotFoundError,
    PredictionExecutionError,
)
from app.services.vk_client import (
    VkApiError,
    VkClientError,
    VkEmptyResponseError,
    VkPermissionDeniedError,
    VkPrivateProfileError,
    VkUnsupportedScenarioError,
    VkUserUnavailableError,
)
from app.schemas.analysis import (
    AnalysisHistoryItem,
    PostCommentsAnalyzeRequest,
    PostCommentsAnalyzeResponse,
    ProfileAnalyzeRequest,
    ProfileAnalyzeResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.auth_service import ROLE_ADMIN, ROLE_ANALYST


router = APIRouter()


@router.post("/analyze/profile", response_model=ProfileAnalyzeResponse, status_code=status.HTTP_201_CREATED)
def analyze_profile(
    payload: ProfileAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> ProfileAnalyzeResponse:
    try:
        return service.analyze_profile(db, payload.profile_url, requested_by_user_id=user.id)
    except (VkUserUnavailableError, VkPrivateProfileError, VkEmptyResponseError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (VkPermissionDeniedError, VkUnsupportedScenarioError) as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except VkApiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except VkClientError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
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


@router.post(
    "/analyze/post-comments",
    response_model=PostCommentsAnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
)
def analyze_post_comments(
    payload: PostCommentsAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> PostCommentsAnalyzeResponse:
    try:
        return service.analyze_post_comments(db, payload.post_url, requested_by_user_id=user.id)
    except (VkUserUnavailableError, VkPrivateProfileError, VkEmptyResponseError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (VkPermissionDeniedError, VkUnsupportedScenarioError) as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except VkApiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except VkClientError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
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


@router.get("/analyses", response_model=List[AnalysisHistoryItem])
def list_analyses(
    db: Session = Depends(get_db),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> List[AnalysisHistoryItem]:
    analyses = AnalysisRepository(db).list_recent_analyses(limit=20)
    return [
        AnalysisHistoryItem(
            id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            status=analysis.status,
            created_at=analysis.created_at,
            results_count=len(analysis.items),
            summary_json=analysis.summary_json,
        )
        for analysis in analyses
    ]
