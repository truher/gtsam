/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * ProjectionFactor, but with pose2 (robot on the floor)
 *
 * This factor is useful for high-school robotics competitions,
 * which run robots on the floor, with use fixed maps and fiducial
 * markers.
 *
 * @see https://www.firstinspires.org/
 *
 * @file PlanarProjectionFactor.h
 * @brief for planar smoothing
 * @date Dec 2, 2024
 * @author joel@truher.org
 */
#pragma once

#include <gtsam/base/Lie.h>
#include <gtsam/base/Testable.h>
#include <gtsam/geometry/Cal3DS2.h>
#include <gtsam/geometry/CalibratedCamera.h>
#include <gtsam/geometry/PinholeCamera.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace gtsam {

    /**
     * @class PlanarProjectionFactorBase
     * @brief Camera projection for robot on the floor.  Measurement is camera pixels.
     */
    class PlanarProjectionFactorBase {
    protected:
        PlanarProjectionFactorBase() {}

        /**
         * @param measured pixels in the camera frame
         */
        PlanarProjectionFactorBase(const Point2& measured) : measured_(measured) {}

        /**
         * Predict the projection of the landmark in camera pixels.
         *
         * @param landmark point3 of the target
         * @param wTb "world to body": planar pose2 of vehicle body frame in world frame
         * @param bTc "body to camera": camera pose in body frame, oriented parallel to pose2 zero i.e. +x
         * @param calib camera calibration with distortion
         * @param Hlandmark jacobian
         * @param HwTb jacobian
         * @param HbTc jacobian
         * @param Hcalib jacobian
         */
        Point2 predict(
            const Point3& landmark,
            const Pose2& wTb,
            const Pose3& bTc,
            const Cal3DS2& calib,
            OptionalJacobian<2, 3> Hlandmark = {}, // (x, y, z)
            OptionalJacobian<2, 3> HwTb = {}, // (x, y, theta)
            OptionalJacobian<2, 6> HbTc = {}, // (rx, ry, rz, x, y, theta)
            OptionalJacobian<2, 9> Hcalib = {}
        ) const {
            try {
                Matrix63 Hp; // 6x3
                Matrix66 H0; // 6x6
                Pose3 wTc = Pose3::FromPose2(wTb, HwTb ? &Hp : nullptr).compose(bTc, HwTb ? &H0 : nullptr);
                PinholeCamera<Cal3DS2> camera = PinholeCamera<Cal3DS2>(wTc, calib);
                if (HwTb || HbTc) {
                    // Dpose is for pose3 (R,t)
                    Matrix26 Dpose;
                    Point2 result = camera.project(landmark, Dpose, Hlandmark, Hcalib);
                    if (HbTc)
                        *HbTc = Dpose;
                    if (HwTb)
                        *HwTb = Dpose * H0 * Hp;
                    return result;
                } else {
                    return camera.project(landmark, {}, {}, {});
                }
            } catch (CheiralityException& e) {
                // Avoid spamming stdout
                // std::cout << "****** CHIRALITY EXCEPTION ******\n";
                if (Hlandmark) *Hlandmark = Matrix::Zero(2, 3);
                if (HwTb) *HwTb = Matrix::Zero(2, 3);
                if (HbTc) *HbTc = Matrix::Zero(2, 6);
                if (Hcalib) *Hcalib = Matrix::Zero(2, 9);
                // return a prediction far out of frame
                return Point2(-1.0 * calib.px(), -1.0 * calib.py());
            }
        }

        Point2 measured_; // pixel measurement
    };


    /**
     * @class PlanarProjectionFactor1
     * @brief One variable: the pose.
     * Landmark, camera offset, camera calibration are constant.
     * This is intended for localization within a known map.
     */
    class PlanarProjectionFactor1
        : public PlanarProjectionFactorBase, public NoiseModelFactorN<Pose2> {
    public:
        typedef NoiseModelFactorN<Pose2> Base;
        using Base::evaluateError;
        PlanarProjectionFactor1() {}

        ~PlanarProjectionFactor1() override {}

        /// @return a deep copy of this factor
        NonlinearFactor::shared_ptr clone() const override {
            return std::static_pointer_cast<NonlinearFactor>(
                NonlinearFactor::shared_ptr(new PlanarProjectionFactor1(*this)));
        }

        void print(
            const std::string& s = "",
            const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
            std::cout << s << "PlanarProjectionFactor1("
                << keyFormatter(this->key<1>()) << ")\n";
            std::cout << "  measured: (" << measured_.x() << ", " << measured_.y() << ")\n";
            this->noiseModel_->print("  noise model: ");
        }

        /**
         * @brief constructor for known landmark, offset, and calibration
         * @param poseKey index of the robot pose2 in the z=0 plane
         * @param landmark point3 in the world
         * @param measured corresponding point2 in the camera frame
         * @param bTc "body to camera": constant camera offset from pose
         * @param calib constant camera calibration
         * @param model stddev of the measurements, ~one pixel?
         */
        PlanarProjectionFactor1(
            Key poseKey,
            const Point3& landmark,
            const Point2& measured,
            const Pose3& bTc,
            const Cal3DS2& calib,
            const SharedNoiseModel& model = {})
            : PlanarProjectionFactorBase(measured),
            NoiseModelFactorN<Pose2>(model, poseKey),
            landmark_(landmark),
            bTc_(bTc),
            calib_(calib) {}

        /**
         * @param wTb "world to body": estimated pose2
         * @param HwTb jacobian
         */
        Vector evaluateError(const Pose2& wTb, OptionalMatrixType HwTb) const override {
            return predict(landmark_, wTb, bTc_, calib_, {}, HwTb, {}, {}) - measured_;
        }

    private:
        Point3 landmark_; // landmark
        Pose3 bTc_; // "body to camera": camera offset to robot pose
        Cal3DS2 calib_; // camera calibration
    };

    template<>
    struct traits<PlanarProjectionFactor1> :
        public Testable<PlanarProjectionFactor1> {};

    /**
     * @class PlanarProjectionFactor2
     * @brief Two unknowns: the pose and the landmark.
     * Camera offset and calibration are constant.
     * This is similar to GeneralSFMFactor, used for SLAM.
    */
    class PlanarProjectionFactor2
        : public PlanarProjectionFactorBase,
          public NoiseModelFactorT<Vector2, Pose2, Point3> {
    public:
        using Base = NoiseModelFactorT<Vector2, Pose2, Point3>;
        using Base::evaluateError;

        PlanarProjectionFactor2() {}

        ~PlanarProjectionFactor2() override {}

        /// @return a deep copy of this factor
        NonlinearFactor::shared_ptr clone() const override {
            return std::static_pointer_cast<NonlinearFactor>(
                NonlinearFactor::shared_ptr(new PlanarProjectionFactor2(*this)));
        }

        void print(
            const std::string& s = "",
            const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
            std::cout << s << "PlanarProjectionFactor2("
                << keyFormatter(this->key<1>()) << ", "
                << keyFormatter(this->key<2>()) << ")\n";
            std::cout << "  measured: (" << measured_.x() << ", " << measured_.y() << ")\n";
            this->noiseModel_->print("  noise model: ");
        }

        /**
         * @brief constructor for variable landmark, known offset and calibration
         * @param poseKey index of the robot pose2 in the z=0 plane
         * @param landmarkKey index of the landmark point3
         * @param measured corresponding point in the camera frame
         * @param bTc "body to camera": constant camera offset from pose
         * @param calib constant camera calibration
         * @param model stddev of the measurements, ~one pixel?
         */
        PlanarProjectionFactor2(
            Key poseKey,
            Key landmarkKey,
            const Point2& measured,
            const Pose3& bTc,
            const Cal3DS2& calib,
            const SharedNoiseModel& model = {})
            : PlanarProjectionFactorBase(measured),
            Base(model, poseKey, landmarkKey),
            bTc_(bTc),
            calib_(calib) {}

        /**
         * @param wTb "world to body": estimated pose2
         * @param landmark estimated landmark
         * @param HwTb jacobian
         * @param Hlandmark jacobian
         */
        Vector2 evaluateError(
            const Pose2& wTb,
            const Point3& landmark,
            OptionalMatrixType HwTb,
            OptionalMatrixType Hlandmark) const override {
            return predict(landmark, wTb, bTc_, calib_, Hlandmark, HwTb, {}, {}) - measured_;
        }

    private:
        Pose3 bTc_; // "body to camera": camera offset to robot pose
        Cal3DS2 calib_; // camera calibration
    };

    template<>
    struct traits<PlanarProjectionFactor2> :
        public Testable<PlanarProjectionFactor2> {};

    /**
     * @class PlanarProjectionFactor3
     * @brief Three unknowns: the pose, the camera offset, and the camera calibration.
     * Landmark is constant.
     * This is intended to be used for camera calibration.
    */
    class PlanarProjectionFactor3
        : public PlanarProjectionFactorBase,
          public NoiseModelFactorT<Vector2, Pose2, Pose3, Cal3DS2> {
    public:
        using Base = NoiseModelFactorT<Vector2, Pose2, Pose3, Cal3DS2>;
        using Base::evaluateError;

        PlanarProjectionFactor3() {}

        ~PlanarProjectionFactor3() override {}

        /// @return a deep copy of this factor
        NonlinearFactor::shared_ptr clone() const override {
            return std::static_pointer_cast<NonlinearFactor>(
                NonlinearFactor::shared_ptr(new PlanarProjectionFactor3(*this)));
        }

        void print(
            const std::string& s = "",
            const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
            std::cout << s << "PlanarProjectionFactor3("
                << keyFormatter(this->key<1>()) << ", "
                << keyFormatter(this->key<2>()) << ", "
                << keyFormatter(this->key<3>()) << ")\n";
            std::cout << "  measured: (" << measured_.x() << ", " << measured_.y() << ")\n";
            this->noiseModel_->print("  noise model: ");
        }

        /**
         * @brief constructor for variable pose, offset, and calibration, known landmark.
         * @param poseKey index of the robot pose2 in the z=0 plane
         * @param offsetKey index of camera offset from pose
         * @param calibKey index of camera calibration
         * @param landmark point3 in the world
         * @param measured corresponding point2 in the camera frame
         * @param model stddev of the measurements, ~one pixel?
         */
        PlanarProjectionFactor3(Key poseKey, Key offsetKey, Key calibKey,
                                const Point3& landmark, const Point2& measured,
                                const SharedNoiseModel& model = {})
            : PlanarProjectionFactorBase(measured),
              Base(model, poseKey, offsetKey, calibKey),
              landmark_(landmark) {}

        /**
         * @param wTb "world to body": estimated pose2
         * @param bTc "body to camera": pose3 offset from pose2 +x
         * @param calib calibration
         * @param HwTb pose jacobian
         * @param HbTc offset jacobian
         * @param Hcalib calibration jacobian
         */
        Vector2 evaluateError(
            const Pose2& wTb,
            const Pose3& bTc,
            const Cal3DS2& calib,
            OptionalMatrixType HwTb,
            OptionalMatrixType HbTc,
            OptionalMatrixType Hcalib) const override {
            return predict(landmark_, wTb, bTc, calib, {}, HwTb, HbTc, Hcalib) - measured_;
        }

    private:
        Point3 landmark_; // landmark
    };

    template<>
    struct traits<PlanarProjectionFactor3> :
        public Testable<PlanarProjectionFactor3> {};

   /**
     * @class PlanarProjectionFactor4
     * @brief One variable: the pose.
     * Landmark and camera offset are constant.
     * Uses CalibratedCamera, so measurements should be normalized.
     * This is intended for fast localization within a known map.
     */
    class PlanarProjectionFactor4 : public NoiseModelFactorT<Vector2, Pose2> {
    public:
        using Base = NoiseModelFactorT<Vector2, Pose2>;
        using Base::evaluateError;
        PlanarProjectionFactor4() {}

        ~PlanarProjectionFactor4() override {}

        /// @return a deep copy of this factor
        NonlinearFactor::shared_ptr clone() const override {
            return std::static_pointer_cast<NonlinearFactor>(
                NonlinearFactor::shared_ptr(new PlanarProjectionFactor4(*this)));
        }

        void print(
            const std::string& s = "",
            const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
            std::cout << s << "PlanarProjectionFactor4("
                << keyFormatter(this->key<1>()) << ")\n";
            std::cout << "  measured: (" << measured_.x() << ", " << measured_.y() << ")\n";
            this->noiseModel_->print("  noise model: ");
        }

        /**
         * @brief constructor for known landmark, offset, and calibration
         * @param poseKey index of the robot pose2 in the z=0 plane
         * @param landmark point3 in the world
         * @param measured corresponding point2 in the camera frame, normalized
         * @param bTc "body to camera": constant camera offset from pose
         * @param model stddev of the measurements
         */
        PlanarProjectionFactor4(
            Key poseKey,
            const Point3& landmark,
            const Point2& measured,
            const Pose3& bTc,
            const SharedNoiseModel& model = {})
            : Base(model, poseKey),
            measured_(measured),
            landmark_(landmark),
            bTc_(bTc) {}

        /**
         * @param wTb "world to body": estimated pose2
         * @param HwTb jacobian
         */
        Vector2 evaluateError(const Pose2& wTb, OptionalMatrixType HwTb) const override {
            return predict(wTb, HwTb) - measured_;
        }

        /**
         * Predict the projection of the landmark in camera pixels.
         *
         * @param wTb "world to body": planar pose2 of vehicle body frame in world frame
         * @param HwTb jacobian, 2x3
         */
        Point2 predict(const Pose2& wTb, OptionalJacobian<2, 3> HwTb) const {
            try {
                if (HwTb) {
                    Matrix63 Hp; // 6x3
                    Matrix66 H0; // 6x6
                    Pose3 wTc = Pose3::FromPose2(wTb, &Hp).compose(bTc_, &H0);
                    Matrix26 Dpose;
                    Point2 result = CalibratedCamera(wTc).project2(landmark_, Dpose, {});
                    *HwTb = Dpose * H0 * Hp;
                    return result;
                } else {
                    Pose3 wTc = Pose3::FromPose2(wTb, {}).compose(bTc_, {});
                    return CalibratedCamera(wTc).project2(landmark_, {}, {});
                }
            } catch (CheiralityException& e) {
                if (HwTb) *HwTb = Matrix::Zero(2, 3);
                return Point2(-3.0, -3.0);
            }
        }

    private:
        Point2 measured_; // pixel measurement
        Point3 landmark_; // landmark
        Pose3 bTc_; // "body to camera": camera offset to robot pose
    };

    template<>
    struct traits<PlanarProjectionFactor4> :
        public Testable<PlanarProjectionFactor4> {};

  /**
     * @class PlanarProjectionFactor5
     * @brief Two variables: poses which bracket the measurement.
     * Landmark and camera offset are constant.
     * Uses CalibratedCamera, so measurements should be normalized.
     * Interpolates between the two poses, using alpha [0,1].
     * This is intended for fast localization within a known map, using
     * a rolling-shutter camera.
     */
    class PlanarProjectionFactor5 : public NoiseModelFactorT<Vector2, Pose2, Pose2> {
    public:
        using Base = NoiseModelFactorT<Vector2, Pose2, Pose2>;
        using Base::evaluateError;
        PlanarProjectionFactor5() {}

        ~PlanarProjectionFactor5() override {}

        /// @return a deep copy of this factor
        NonlinearFactor::shared_ptr clone() const override {
            return std::static_pointer_cast<NonlinearFactor>(
                NonlinearFactor::shared_ptr(new PlanarProjectionFactor5(*this)));
        }

        void print(
            const std::string& s = "",
            const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
            std::cout << s << "PlanarProjectionFactor5("
                << keyFormatter(this->key<1>()) << ", "
                << keyFormatter(this->key<2>()) << ", alpha="
                << alpha_ << ")\n";
            std::cout << "  measured: (" << measured_.x() << ", " << measured_.y() << ")\n";
            this->noiseModel_->print("  noise model: ");
        }

        /**
         * @brief constructor for known landmark, offset, and calibration
         * @param poseKey_a index of the first robot pose2 in the z=0 plane
         * @param poseKey_b index of the second robot pose2 in the z=0 plane
         * @param alpha interpolation parameter
         * @param landmark point3 in the world
         * @param measured corresponding point2 in the camera frame, normalized
         * @param bTc "body to camera": constant camera offset from pose
         * @param model stddev of the measurements
         */
        PlanarProjectionFactor5(
            Key poseKey_a,
            Key poseKey_b,
            double alpha,
            const Point3& landmark,
            const Point2& measured,
            const Pose3& bTc,
            const SharedNoiseModel& model = {})
            : Base(model, poseKey_a, poseKey_b),
            alpha_(alpha),
            landmark_(landmark),
            measured_(measured),
            bTc_(bTc) {}

        /**
         * @param wTb "world to body": estimated pose2
         * @param HwTb jacobian
         */
        Vector2 evaluateError(const Pose2& wTb_a, const Pose2& wTb_b,
            OptionalMatrixType HwTb_a, OptionalMatrixType HwTb_b) const override {
            return predict(wTb_a, wTb_b, HwTb_a, HwTb_b) - measured_;
        }

        /**
         * Predict the projection of the landmark in camera pixels.
         *
         * @param wTb_a  "world to body": first planar pose2 of vehicle body frame in world frame
         * @param wTb_b  "world to body": second planar pose2 of vehicle body frame in world frame
         * @param HwTb_a jacobian, 2x3
         * @param HwTb_b jacobian, 2x3
         */
        Point2 predict(const Pose2& wTb_a, const Pose2& wTb_b,
            OptionalJacobian<2, 3> HwTb_a, OptionalJacobian<2, 3> HwTb_b) const {
            try {
                Matrix33 Hi_a;
                Matrix33 Hi_b;
                Pose2 wTb = interpolate<Pose2>(wTb_a, wTb_b, alpha_, Hi_a, Hi_b);
                if (HwTb_a || HwTb_b) {
                    Matrix63 Hp;
                    Matrix66 HbTc;
                    Pose3 wTc = Pose3::FromPose2(wTb, &Hp).compose(bTc_, &HbTc);
                    Matrix26 Dpose;
                    Point2 result = CalibratedCamera(wTc).project2(landmark_, Dpose, {});
                    if (HwTb_a) *HwTb_a = Dpose * HbTc * Hp * Hi_a;
                    if (HwTb_b) *HwTb_b = Dpose * HbTc * Hp * Hi_b;
                    return result;
                } else {
                    Pose3 wTc = Pose3::FromPose2(wTb, {}).compose(bTc_, {});
                    return CalibratedCamera(wTc).project2(landmark_, {}, {});
                }
            } catch (CheiralityException& e) {
                if (HwTb_a) *HwTb_a = Matrix::Zero(2, 3);
                if (HwTb_b) *HwTb_b = Matrix::Zero(2, 3);
                return Point2(-3.0, -3.0);
            }
        }

    private:
        double alpha_; // interpolation parameter [0, 1]
        Point3 landmark_; // landmark
        Point2 measured_; // pixel measurement
        Pose3 bTc_; // "body to camera": camera offset to robot pose
    };

    template<>
    struct traits<PlanarProjectionFactor5> :
        public Testable<PlanarProjectionFactor5> {};

} // namespace gtsam
